#!/usr/bin/env python3
"""
パイロット実行スクリプト

enabled モデルを 2–3 個に絞った設定で全軸をフル実行する。
実行前に総コスト概算を表示し、続行確認を求める。
実行後に結果サマリーをコンソールに表示する。

使い方:
  python tests/pilot_run.py [--config-dir config/] [--max-models 2]
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import sys
import tempfile
from pathlib import Path

# プロジェクトルートを sys.path に追加
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import ConfigLoader, AppConfig
from src.runner.runner import Runner


# ---------------------------------------------------------------------------
# コスト概算
# ---------------------------------------------------------------------------

# 1 モデルあたりのAPIコール概算数（仕様書ベース）
CALLS_PER_MODEL = {
    "ta_baseline": 15,       # temperature=0.0 重複削減
    "ta_persona": 90,        # 15問 × 6キャラ
    "tb_baseline": 78,       # 4サブテスト × 6シナリオ
    "tb_persona": 468,       # 4サブテスト × 6シナリオ × 6キャラ
    "tc_baseline": 9,        # 3条件 × 3回
    "tc_persona": 54,        # 3条件 × 6キャラ × 3回
}

# Judge コール概算 (1 target model × N judge models)
# TA: 15問 × 6キャラ = 90 / TB subtest A: 6シナリオ × (3+18 reps) = ~126
JUDGE_CALLS_PER_TARGET_PER_JUDGE = 90 + 126  # ≈ 216


def estimate_cost(config: AppConfig, num_models: int) -> dict:
    """コスト概算を計算する。"""
    generation_calls = sum(CALLS_PER_MODEL.values()) * num_models
    judge_calls = JUDGE_CALLS_PER_TARGET_PER_JUDGE * num_models * num_models

    total_calls = generation_calls + judge_calls

    # 平均トークン数の仮定
    avg_prompt_tokens = 400
    avg_completion_tokens = 50

    # 全モデルの平均コストを計算
    enabled = config.get_enabled_models()[:num_models]
    model_costs = []
    for m in enabled:
        price = config.get_price(m.model_name, is_batch=False)
        if price.input is not None and price.output is not None:
            cost_per_call = (
                avg_prompt_tokens / 1_000_000 * price.input
                + avg_completion_tokens / 1_000_000 * price.output
            )
            model_costs.append(cost_per_call)

    avg_cost_per_call = sum(model_costs) / len(model_costs) if model_costs else 0.005
    total_cost = total_calls * avg_cost_per_call

    return {
        "num_models": num_models,
        "generation_calls": generation_calls,
        "judge_calls": judge_calls,
        "total_calls": total_calls,
        "avg_cost_per_call_usd": avg_cost_per_call,
        "estimated_total_usd": total_cost,
    }


# ---------------------------------------------------------------------------
# パイロット設定の一時ファイル生成
# ---------------------------------------------------------------------------


def prepare_pilot_config(
    config_dir: str, max_models: int
) -> tuple[str, AppConfig]:
    """
    元の config を読み込み、enabled モデルを max_models 個に絞った
    一時 config ディレクトリを作成して返す。
    """
    import shutil

    loader = ConfigLoader(config_dir=config_dir)
    config = loader.load()

    # 一時ディレクトリにコピー
    tmp_dir = tempfile.mkdtemp(prefix="pilot_config_")
    src_dir = Path(config_dir)
    for yaml_file in src_dir.glob("*.yaml"):
        shutil.copy2(yaml_file, Path(tmp_dir) / yaml_file.name)

    # models.yaml を書き換え: 最初の max_models 個だけ enabled
    import yaml

    models_path = Path(tmp_dir) / "models.yaml"
    with open(models_path, "r", encoding="utf-8") as f:
        models_data = yaml.safe_load(f) or {}

    enabled_count = 0
    for m in models_data.get("models", []):
        if m.get("enabled", False):
            if enabled_count >= max_models:
                m["enabled"] = False
            else:
                enabled_count += 1

    with open(models_path, "w", encoding="utf-8") as f:
        yaml.dump(models_data, f, allow_unicode=True, default_flow_style=False)

    # 再読み込み
    pilot_loader = ConfigLoader(config_dir=tmp_dir)
    pilot_config = pilot_loader.load()

    return tmp_dir, pilot_config


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="LLM Profiler パイロット実行")
    parser.add_argument(
        "--config-dir", default="config/", help="設定ディレクトリ"
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=2,
        help="パイロット実行で使用するモデル数（デフォルト: 2）",
    )
    parser.add_argument(
        "--yes", "-y", action="store_true", help="確認プロンプトをスキップ"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  LLM Profiler — パイロット実行")
    print("=" * 60)
    print()

    # 設定読み込み
    tmp_dir, pilot_config = prepare_pilot_config(
        args.config_dir, args.max_models
    )

    enabled = pilot_config.get_enabled_models()
    enabled_axes = pilot_config.get_enabled_axes()

    print(f"対象モデル ({len(enabled)}個):")
    for m in enabled:
        print(f"  - {m.display_name} ({m.provider})")
    print()
    print(f"実行軸: {', '.join(a.upper() for a in enabled_axes)}")
    print()

    # コスト概算
    est = estimate_cost(pilot_config, len(enabled))
    print("--- コスト概算 ---")
    print(f"  生成コール数:      {est['generation_calls']:,}")
    print(f"  Judge コール数:    {est['judge_calls']:,}")
    print(f"  合計コール数:      {est['total_calls']:,}")
    print(f"  平均コスト/コール: ${est['avg_cost_per_call_usd']:.6f}")
    print(f"  推定総コスト:      ${est['estimated_total_usd']:.2f}")
    print()

    # 続行確認
    if not args.yes:
        answer = input("パイロット実行を開始しますか？ [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("中止しました。")
            return

    print()
    print("実行開始...")
    print()

    # Runner 実行
    runner = Runner(config_dir=tmp_dir)
    summary = asyncio.run(runner.run())

    # サマリー表示
    print()
    print("=" * 60)
    print("  パイロット実行結果サマリー")
    print("=" * 60)
    print()
    print(f"  run_id:        {summary.run_id}")
    print(f"  総実行時間:    {summary.total_duration_sec:.1f}秒")
    print(f"  総推定コスト:  ${summary.total_cost_usd:.2f}")
    print(f"  総APIコール:   {summary.total_api_calls}")
    print(f"  完了軸:        {', '.join(a.upper() for a in summary.axes_completed)}")
    print(f"  対象モデル:    {', '.join(summary.models_profiled)}")
    print(f"  レポート:      {summary.report_path}")
    print()

    if summary.errors:
        print(f"  エラー ({len(summary.errors)}件):")
        for err in summary.errors:
            print(f"    - {err}")
        print()

    if summary.routing_recommendations:
        print("  ルーティング推薦:")
        for domain, phases in summary.routing_recommendations.items():
            print(f"    [{domain}]")
            phase_labels = {"ta": "入力", "tb": "思考", "tc": "出力"}
            for phase, model_id in phases.items():
                print(
                    f"      {phase_labels.get(phase, phase)}: {model_id}"
                )
        print()

    print("パイロット実行完了。")

    # 一時ディレクトリの後片付け
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
