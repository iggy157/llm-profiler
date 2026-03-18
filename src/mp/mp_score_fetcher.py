"""
HuggingFace Open LLM Leaderboard から MPスコアを自動取得する。
依存: datasets ライブラリ（pip install datasets）

取得可能なメトリクス（HFリーダーボード掲載分）:
  - gpqa_diamond: GPQA Diamond スコア
  - ifbench: IFEval スコア（IFBenchの近似値として使用）

取得不可・手動更新が必要なもの:
  - simpleqa: OpenAI公開データから手動取得
  - aa_lcr / aa_omniscience / aa_intelligence_index: Artificial Analysis（手動）
  - tau2_bench_telecom: Artificial Analysis（手動）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import yaml

logger = logging.getLogger("llm_profiler")

# HuggingFaceリーダーボードのデータセットID
HF_LEADERBOARD_DATASET = "open-llm-leaderboard/results"

# HFのカラム名 → scores.yamlのメトリクス名 のマッピング
HF_COLUMN_MAP = {
    "gpqa:gpqa_diamond_zeroshot_cot": "gpqa_diamond",
    "ifeval:strict:prompt_level_strict_acc": "ifbench",
}

# 手動更新が必要なメトリクスのURL
MANUAL_METRIC_URLS = {
    "simpleqa": "https://openai.com/index/introducing-simpleqa/",
    "aa_lcr": "https://artificialanalysis.ai/evaluations/long-context-reasoning",
    "aa_omniscience": "https://artificialanalysis.ai/evaluations/omniscience",
    "aa_intelligence_index": "https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index",
    "tau2_bench_telecom": "https://artificialanalysis.ai/evaluations/tau2-bench",
}


@dataclass
class UpdateReport:
    updated: int
    skipped: int
    not_found: List[str]
    manual_required: List[str]


def fetch_from_huggingface(
    model_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    指定モデルのスコアをHFリーダーボードから取得して返す。
    model_names: APIモデル名のリスト（例: ["gpt-4o", "claude-opus-4-5"]）
    戻り値: {model_name: {metric_name: score}}
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError(
            "datasets ライブラリが必要です: pip install datasets"
        )

    try:
        ds = load_dataset(HF_LEADERBOARD_DATASET, split="train")
    except Exception as e:
        raise RuntimeError(f"HuggingFaceからのデータ取得に失敗しました: {e}")

    results: Dict[str, Dict[str, float]] = {}
    model_set = set(model_names)

    for row in ds:
        model_name = row.get("model_name_for_query", "")
        if model_name not in model_set:
            continue
        scores: Dict[str, float] = {}
        for hf_col, metric_name in HF_COLUMN_MAP.items():
            value = row.get(hf_col)
            if value is not None:
                scores[metric_name] = float(value)
        if scores:
            results[model_name] = scores

    return results


def update_scores_yaml(
    fetched: Dict[str, Dict[str, float]],
    scores_yaml_path: str,
) -> UpdateReport:
    """
    取得したスコアで scores.yaml を更新する。
    既存の手動更新値（aa_omniscience 等）は上書きしない。
    """
    with open(scores_yaml_path, "r", encoding="utf-8") as f:
        current = yaml.safe_load(f) or {}

    if "scores" not in current:
        current["scores"] = {}
    if "metadata" not in current:
        current["metadata"] = {}

    updated_count = 0
    skipped_count = 0
    not_found: List[str] = []

    for model_name, new_scores in fetched.items():
        if model_name not in current["scores"]:
            not_found.append(model_name)
            continue
        for metric, value in new_scores.items():
            current["scores"][model_name][metric] = value
            updated_count += 1

    current["metadata"]["last_updated"] = datetime.now().strftime("%Y-%m-%d")

    with open(scores_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(current, f, allow_unicode=True, default_flow_style=False)

    manual_required = current.get("metadata", {}).get("manual_metrics", [])

    return UpdateReport(
        updated=updated_count,
        skipped=skipped_count,
        not_found=not_found,
        manual_required=manual_required,
    )
