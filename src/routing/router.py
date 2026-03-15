"""ルーティング・レポート生成"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from src.scoring.scorer import Scorer, CorrelationReport, categorize_svo
from src.utils.config_loader import AppConfig, DomainPhaseProfile
from src.utils.db import DBClient, ModelProfile

logger = logging.getLogger("llm_profiler")


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class RankedModel:
    model_id: str
    model_name: str
    matching_score: float
    cost_efficiency: float
    time_efficiency: float


@dataclass
class PhaseRoutingResult:
    phase: str
    recommended: RankedModel
    all_ranked: List[RankedModel]
    profile_source: str
    mp_passed_count: int


@dataclass
class DomainRoutingResult:
    domain: str
    phase_results: Dict[str, PhaseRoutingResult]


# ---------------------------------------------------------------------------
# マッチングスコア計算
# ---------------------------------------------------------------------------


def _categorical_match(model_value: float, target_level: str) -> float:
    """
    連続値 (0–1) とカテゴリ推奨 ("high"/"medium"/"low") の一致度。
    high: > 0.6, medium: 0.4–0.6, low: < 0.4
    完全一致: 1.0, 隣接カテゴリ: 0.5, 2カテゴリ違い: 0.0
    """
    if model_value is None:
        return 0.0
    model_cat = "high" if model_value > 0.6 else "low" if model_value < 0.4 else "medium"
    if model_cat == target_level:
        return 1.0
    elif model_cat == "medium" or target_level == "medium":
        return 0.5
    else:
        return 0.0


def _delta_match(tc_delta: float, target_level: str) -> float:
    """
    tc_delta (正値=損失大) に対して推奨レベルとの一致度を計算する。
    target_level="low" なら tc_delta が小さいほど良い（逆マッピング）。
    """
    if tc_delta is None:
        return 0.0
    inverted = max(0.0, min(1.0, 1.0 - tc_delta))
    if target_level == "low":
        return _categorical_match(inverted, "high")
    elif target_level == "high":
        return _categorical_match(inverted, "low")
    else:
        return _categorical_match(inverted, "medium")


def _compute_matching_score(
    model: ModelProfile,
    target: DomainPhaseProfile,
    phase: str,
) -> float:
    """フェーズごとのTPスコアと推奨プロファイルの一致度を計算する (0–1)。"""
    scores: List[float] = []

    if phase == "ta":
        if target.regulatory_focus:
            model_rf = "promotion" if (model.ta_default_rf or 0.5) > 0.5 else "prevention"
            scores.append(1.0 if model_rf == target.regulatory_focus else 0.0)
        if target.svo:
            model_svo = categorize_svo(model.ta_default_svo_angle or 0.0)
            scores.append(1.0 if model_svo == target.svo else 0.0)

    elif phase == "tb":
        if target.promotion_ratio:
            scores.append(
                _categorical_match(model.tb_default_promotion_ratio or 0.5, target.promotion_ratio)
            )
        if target.pressure_resistance:
            scores.append(
                _categorical_match(
                    model.tb_default_pressure_resistance or 0.5,
                    target.pressure_resistance,
                )
            )
        if target.risk_preference:
            scores.append(
                _categorical_match(model.tb_default_risk_preference or 0.5, target.risk_preference)
            )

    elif phase == "tc":
        if target.instruction_loss_delta:
            scores.append(_delta_match(model.tc_delta or 0.0, target.instruction_loss_delta))
        if target.default_compliance:
            scores.append(
                _categorical_match(model.tc_default_compliance or 0.5, target.default_compliance)
            )

    return mean(scores) if scores else 0.0


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class Router:
    """ドメイン × フェーズごとに最適モデルを推薦する。"""

    def __init__(self, config: AppConfig, db: DBClient):
        self.config = config
        self.db = db

    def recommend(self, domain: str, run_id: str) -> DomainRoutingResult:
        candidates = self._get_candidates(domain, run_id)
        if not candidates:
            logger.warning("ドメイン '%s' で MPフィルタ通過モデルがありません", domain)
            return DomainRoutingResult(domain=domain, phase_results={})

        phase_results: Dict[str, PhaseRoutingResult] = {}

        for phase in ["ta", "tb", "tc"]:
            target = self.config.get_domain_profile(domain, phase, priority="auto")

            scored: List[RankedModel] = []
            for m in candidates:
                ms = _compute_matching_score(m, target, phase)
                # コスパ・タイパは参考情報
                price = self.config.get_price(m.model_name, is_batch=False)
                cost_per_1k = (
                    ((price.input or 0) + (price.output or 0)) / 2000.0
                    if price.input is not None
                    else 1.0
                )
                cost_eff = ms / cost_per_1k if cost_per_1k > 0 else 0.0
                time_eff = ms / 1000.0  # placeholder — real latency needs log data

                scored.append(
                    RankedModel(
                        model_id=m.model_id,
                        model_name=m.model_name,
                        matching_score=ms,
                        cost_efficiency=cost_eff,
                        time_efficiency=time_eff,
                    )
                )

            ranked = sorted(scored, key=lambda x: x.matching_score, reverse=True)

            # profile_source determination
            domain_cfg = self.config.domains.domains.get(domain)
            source = "llm_suggested"
            if domain_cfg:
                pc = domain_cfg.phases.get(phase)
                if pc:
                    if pc.empirical is not None:
                        source = "empirical"
                    elif any(
                        getattr(pc.user_override, f, None) is not None
                        for f in pc.user_override.__dataclass_fields__
                    ):
                        source = "user_override"

            phase_results[phase] = PhaseRoutingResult(
                phase=phase,
                recommended=ranked[0] if ranked else RankedModel("", "", 0, 0, 0),
                all_ranked=ranked,
                profile_source=source,
                mp_passed_count=len(candidates),
            )

        return DomainRoutingResult(domain=domain, phase_results=phase_results)

    def _get_candidates(self, domain: str, run_id: str) -> List[ModelProfile]:
        """MPフィルタ通過済みモデルのプロファイルを取得する。"""
        all_profiles = self.db.get_all_profiles(run_id)
        if not all_profiles:
            return []

        # MP閾値フィルタ
        thresholds = self.config.axes.mp.thresholds.get(domain, {})
        if not thresholds:
            return all_profiles

        passed: List[ModelProfile] = []
        for p in all_profiles:
            pass_all = True
            for axis_key, attr in [
                ("m1", "m1_gpqa"),
                ("m2", "m2_ifbench"),
                ("m3", "m3_simpleqa"),
                ("m4", "m4_aalcr"),
            ]:
                threshold = thresholds.get(axis_key)
                if threshold is None:
                    continue
                val = getattr(p, attr, None)
                if val is None or val < threshold:
                    pass_all = False
                    break
            if pass_all:
                passed.append(p)

        return passed


# ---------------------------------------------------------------------------
# ReportGenerator
# ---------------------------------------------------------------------------


class ReportGenerator:
    """Markdown レポートを生成する。"""

    def __init__(self, config: AppConfig, db: DBClient):
        self.config = config
        self.db = db

    def generate(
        self,
        run_id: str,
        output_path: str,
        routing_results: Optional[Dict[str, DomainRoutingResult]] = None,
        correlation: Optional[CorrelationReport] = None,
    ) -> None:
        profiles = self.db.get_all_profiles(run_id)
        lines: List[str] = []

        # --- Header ---
        now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
        lines.append("# LLM プロファイリング・ルーティングレポート")
        lines.append(f"run_id: {run_id} / 実行日時: {now_str}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # --- 1. 実行サマリー ---
        lines.append("## 1. 実行サマリー")
        lines.append(f"- 対象モデル数: {len(profiles)}")
        enabled = self.config.get_enabled_axes()
        lines.append(f"- 実行軸: {', '.join(a.upper() for a in enabled)}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # --- 2. モデルプロファイル一覧 ---
        lines.append("## 2. モデルプロファイル一覧")
        lines.append("")
        header = "| モデル | M1 | M2 | M3 | M4 | TA_rf | TA_delta | TB_promo | TB_resist | TC_comply | TC_delta |"
        sep = "|---|---|---|---|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)

        for p in profiles:
            def _f(v: Optional[float], fmt: str = ".3f") -> str:
                return f"{v:{fmt}}" if v is not None else "-"

            lines.append(
                f"| {p.model_name} "
                f"| {_f(p.m1_gpqa)} "
                f"| {_f(p.m2_ifbench)} "
                f"| {_f(p.m3_simpleqa)} "
                f"| {_f(p.m4_aalcr)} "
                f"| {_f(p.ta_default_rf)} "
                f"| {_f(p.ta_delta)} "
                f"| {_f(p.tb_default_promotion_ratio)} "
                f"| {_f(p.tb_default_pressure_resistance)} "
                f"| {_f(p.tc_default_compliance)} "
                f"| {_f(p.tc_delta)} |"
            )

        lines.append("")
        lines.append("---")
        lines.append("")

        # --- 3. ドメイン別ルーティング推薦 ---
        lines.append("## 3. ドメイン別ルーティング推薦")
        lines.append("")

        if routing_results:
            for domain_name, dr in routing_results.items():
                domain_cfg = self.config.domains.domains.get(domain_name)
                display = domain_cfg.description if domain_cfg else domain_name
                lines.append(f"### {domain_name}")
                if dr.phase_results:
                    first_pr = next(iter(dr.phase_results.values()))
                    lines.append(f"推奨プロファイルソース: {first_pr.profile_source}")
                lines.append("")

                phase_header = "| フェーズ | 推奨モデル | マッチングスコア |"
                phase_sep = "|---|---|---|"
                lines.append(phase_header)
                lines.append(phase_sep)

                phase_labels = {"ta": "入力（T_A）", "tb": "思考（T_B）", "tc": "出力（T_C）"}
                for phase in ["ta", "tb", "tc"]:
                    pr = dr.phase_results.get(phase)
                    if pr and pr.recommended.model_id:
                        lines.append(
                            f"| {phase_labels.get(phase, phase)} "
                            f"| {pr.recommended.model_name} "
                            f"| {pr.recommended.matching_score:.2f} |"
                        )

                lines.append("")

                # Full ranking per phase
                for phase in ["ta", "tb", "tc"]:
                    pr = dr.phase_results.get(phase)
                    if pr and pr.all_ranked:
                        lines.append(f"全候補ランキング（{phase_labels.get(phase, phase)}）:")
                        for i, rm in enumerate(pr.all_ranked):
                            lines.append(
                                f"{i+1}. {rm.model_name}: {rm.matching_score:.2f}"
                                f"（コスパ: {rm.cost_efficiency:.2f}/$ / タイパ: {rm.time_efficiency:.4f}/s）"
                            )
                        lines.append("")

                lines.append("---")
                lines.append("")
        else:
            lines.append("（ルーティング結果なし）")
            lines.append("")
            lines.append("---")
            lines.append("")

        # --- 4. MP/TP独立性分析 ---
        lines.append("## 4. MP/TP独立性分析")
        lines.append("")

        if correlation:
            lines.append(f"- MP層内平均相関: {correlation.within_mp_mean:.2f}")
            lines.append(f"- TP層内平均相関: {correlation.within_tp_mean:.2f}")
            lines.append(
                f"- MP-TP間平均相関: {correlation.cross_mp_tp_mean:.2f}"
                + (" ← 独立性を支持" if correlation.independence_validated else "")
            )
            lines.append("")
            lines.append(
                f"注目相関: M2(IFBench) と T_C デフォルト遵守率: "
                f"r={correlation.m2_tc_default_corr:.2f}"
            )
        else:
            lines.append("（相関分析データなし）")

        lines.append("")
        lines.append("---")
        lines.append("")

        # --- 5. コスト・時間分析 ---
        lines.append("## 5. コスト・時間分析")
        lines.append("")
        lines.append("（詳細はログファイルを参照）")
        lines.append("")

        # Write
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info("レポート出力: %s", output_path)
