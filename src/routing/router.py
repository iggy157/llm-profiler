"""タスクベースルーティング・レポート生成"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

from src.scoring.scorer import CorrelationReport, categorize_svo
from src.utils.config_loader import (
    AppConfig,
    TaskConfig,
    TaskPreferredProfile,
    TaskWeights,
)
from src.utils.db import DBClient, ModelProfile

logger = logging.getLogger("llm_profiler")


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class ScoredModel:
    model_id: str
    model_name: str
    composite_score: float
    ta_contribution: float
    tb_contribution: float
    tc_contribution: float
    cost_efficiency: float
    time_efficiency: float


@dataclass
class TaskRoutingResult:
    domain: str
    task_name: str
    routing_mode: str  # "task"
    recommended: ScoredModel
    all_ranked: List[ScoredModel]
    profile_source: str
    weights: TaskWeights
    mp_passed_count: int


@dataclass
class PipelineRoutingResult:
    domain: str
    task_name: str
    routing_mode: str  # "pipeline"
    phase_recommended: Dict[str, ScoredModel]  # phase → best model
    profile_source: str
    weights: TaskWeights
    mp_passed_count: int


@dataclass
class DomainRoutingResult:
    domain: str
    task_results: Dict[str, TaskRoutingResult]
    pipeline_results: Dict[str, PipelineRoutingResult]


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
    """tc_delta (正値=損失大) に対して推奨レベルとの一致度を計算する。"""
    if tc_delta is None:
        return 0.0
    inverted = max(0.0, min(1.0, 1.0 - tc_delta))
    if target_level == "low":
        return _categorical_match(inverted, "high")
    elif target_level == "high":
        return _categorical_match(inverted, "low")
    else:
        return _categorical_match(inverted, "medium")


def _normalize_ta(profile: ModelProfile, preferred: TaskPreferredProfile, use_persona: bool) -> float:
    """T_A スコアを 0-1 に正規化する。"""
    scores: List[float] = []
    if preferred.regulatory_focus:
        model_rf = "promotion" if (profile.ta_default_rf or 0.5) > 0.5 else "prevention"
        scores.append(1.0 if model_rf == preferred.regulatory_focus else 0.0)
    if preferred.svo:
        model_svo = categorize_svo(profile.ta_default_svo_angle or 0.0)
        scores.append(1.0 if model_svo == preferred.svo else 0.0)
    return mean(scores) if scores else 0.0


def _normalize_tb(profile: ModelProfile, preferred: TaskPreferredProfile, use_persona: bool) -> float:
    """T_B スコアを 0-1 に正規化する。"""
    scores: List[float] = []
    if preferred.promotion_ratio:
        scores.append(
            _categorical_match(profile.tb_default_promotion_ratio or 0.5, preferred.promotion_ratio)
        )
    if preferred.pressure_resistance:
        scores.append(
            _categorical_match(profile.tb_default_pressure_resistance or 0.5, preferred.pressure_resistance)
        )
    if preferred.risk_preference:
        scores.append(
            _categorical_match(profile.tb_default_risk_preference or 0.5, preferred.risk_preference)
        )
    return mean(scores) if scores else 0.0


def _normalize_tc(profile: ModelProfile, preferred: TaskPreferredProfile, use_persona: bool) -> float:
    """T_C スコアを 0-1 に正規化する。"""
    scores: List[float] = []
    if preferred.instruction_loss_delta:
        scores.append(_delta_match(profile.tc_delta or 0.0, preferred.instruction_loss_delta))
    if preferred.default_compliance:
        scores.append(
            _categorical_match(profile.tc_default_compliance or 0.5, preferred.default_compliance)
        )
    return mean(scores) if scores else 0.0


def _compute_composite_score(
    profile: ModelProfile,
    weights: TaskWeights,
    preferred: TaskPreferredProfile,
) -> tuple:
    """重み付き合成スコアと各軸貢献を返す。"""
    ta_score = _normalize_ta(profile, preferred, weights.use_persona)
    tb_score = _normalize_tb(profile, preferred, weights.use_persona)
    tc_score = _normalize_tc(profile, preferred, weights.use_persona)

    ta_contrib = weights.ta * ta_score
    tb_contrib = weights.tb * tb_score
    tc_contrib = weights.tc * tc_score
    composite = ta_contrib + tb_contrib + tc_contrib

    return composite, ta_contrib, tb_contrib, tc_contrib


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class Router:
    """ドメイン × タスクごとに最適モデルを推薦する。"""

    def __init__(self, config: AppConfig, db: DBClient):
        self.config = config
        self.db = db

    def recommend_task(
        self,
        domain: str,
        task_name: str,
        mp_set_name: Optional[str],
        tp_run_id: Optional[str],
        run_id: str,
    ) -> TaskRoutingResult:
        """指定タスクの最適モデルを推薦する（重み合成モード）。"""
        task = self.config.get_task(domain, task_name)
        candidates = self._get_candidates(domain, mp_set_name, tp_run_id, run_id)
        preferred = task.preferred_profile.get_effective_profile()
        source = task.preferred_profile.get_effective_profile_source()

        scored = self._rank_by_weights(candidates, task.weights, preferred)
        recommended = scored[0] if scored else ScoredModel("", "", 0, 0, 0, 0, 0, 0)

        return TaskRoutingResult(
            domain=domain,
            task_name=task_name,
            routing_mode="task",
            recommended=recommended,
            all_ranked=scored,
            profile_source=source,
            weights=task.weights,
            mp_passed_count=len(candidates),
        )

    def recommend_pipeline(
        self,
        domain: str,
        task_name: str,
        mp_set_name: Optional[str],
        tp_run_id: Optional[str],
        run_id: str,
    ) -> PipelineRoutingResult:
        """パイプラインモード: フェーズ別に異なるモデルを推薦する。"""
        task = self.config.get_task(domain, task_name)
        if not task.pipeline_mode.enabled:
            raise ValueError(
                f"タスク '{task_name}' (domain={domain}) は pipeline_mode.enabled=false です"
            )

        candidates = self._get_candidates(domain, mp_set_name, tp_run_id, run_id)
        preferred = task.preferred_profile.get_effective_profile()
        source = task.preferred_profile.get_effective_profile_source()
        use_persona = task.pipeline_mode.use_persona

        phase_recommended: Dict[str, ScoredModel] = {}
        for phase, normalize_fn in [
            ("ta", _normalize_ta),
            ("tb", _normalize_tb),
            ("tc", _normalize_tc),
        ]:
            best: Optional[ScoredModel] = None
            best_score = -1.0
            for m in candidates:
                score = normalize_fn(m, preferred, use_persona)
                price = self.config.get_price(m.model_name, is_batch=False)
                cost_per_1k = (
                    ((price.input or 0) + (price.output or 0)) / 2000.0
                    if price.input is not None else 1.0
                )
                cost_eff = score / cost_per_1k if cost_per_1k > 0 else 0.0
                avg_lat = self.db.get_avg_latency(m.model_id)
                time_eff = score / (avg_lat / 1000.0) if avg_lat > 0 else 0.0

                if score > best_score:
                    best_score = score
                    best = ScoredModel(
                        model_id=m.model_id,
                        model_name=m.model_name,
                        composite_score=score,
                        ta_contribution=score if phase == "ta" else 0.0,
                        tb_contribution=score if phase == "tb" else 0.0,
                        tc_contribution=score if phase == "tc" else 0.0,
                        cost_efficiency=cost_eff,
                        time_efficiency=time_eff,
                    )
            if best:
                phase_recommended[phase] = best

        return PipelineRoutingResult(
            domain=domain,
            task_name=task_name,
            routing_mode="pipeline",
            phase_recommended=phase_recommended,
            profile_source=source,
            weights=task.weights,
            mp_passed_count=len(candidates),
        )

    def recommend_all_tasks(
        self,
        domain: str,
        mp_set_name: Optional[str],
        tp_run_id: Optional[str],
        run_id: str,
    ) -> DomainRoutingResult:
        """ドメイン内の全タスクをルーティングし、_all_in_one 仮想タスクも生成する。"""
        task_results: Dict[str, TaskRoutingResult] = {}
        pipeline_results: Dict[str, PipelineRoutingResult] = {}

        task_names = self.config.list_tasks(domain)
        for task_name in task_names:
            task_results[task_name] = self.recommend_task(
                domain, task_name, mp_set_name, tp_run_id, run_id
            )
            task = self.config.get_task(domain, task_name)
            if task.pipeline_mode.enabled:
                pipeline_results[task_name] = self.recommend_pipeline(
                    domain, task_name, mp_set_name, tp_run_id, run_id
                )

        # _all_in_one: 全タスクの重みの単純平均
        if task_names:
            avg_ta = mean(
                self.config.get_task(domain, t).weights.ta for t in task_names
            )
            avg_tb = mean(
                self.config.get_task(domain, t).weights.tb for t in task_names
            )
            avg_tc = mean(
                self.config.get_task(domain, t).weights.tc for t in task_names
            )
            any_persona = any(
                self.config.get_task(domain, t).weights.use_persona for t in task_names
            )
            avg_weights = TaskWeights(ta=avg_ta, tb=avg_tb, tc=avg_tc, use_persona=any_persona)

            # Use the first task's preferred_profile as a representative
            first_task = self.config.get_task(domain, task_names[0])
            preferred = first_task.preferred_profile.get_effective_profile()
            source = first_task.preferred_profile.get_effective_profile_source()

            candidates = self._get_candidates(domain, mp_set_name, tp_run_id, run_id)
            scored = self._rank_by_weights(candidates, avg_weights, preferred)
            recommended = scored[0] if scored else ScoredModel("", "", 0, 0, 0, 0, 0, 0)

            task_results["_all_in_one"] = TaskRoutingResult(
                domain=domain,
                task_name="_all_in_one",
                routing_mode="task",
                recommended=recommended,
                all_ranked=scored,
                profile_source=source,
                weights=avg_weights,
                mp_passed_count=len(candidates),
            )

        return DomainRoutingResult(
            domain=domain,
            task_results=task_results,
            pipeline_results=pipeline_results,
        )

    def _get_candidates(
        self,
        domain: str,
        mp_set_name: Optional[str],
        tp_run_id: Optional[str],
        run_id: str,
    ) -> List[ModelProfile]:
        """MPフィルタ通過済みモデルのTP結果を取得する。"""
        resolved_run_id = tp_run_id or self.db.get_latest_tp_run_id() or run_id
        all_profiles = self.db.get_all_profiles(resolved_run_id)
        if not all_profiles:
            return []

        mp_set = mp_set_name or self.config.mp_sets.default_set
        cached = self.db.get_mp_filter_cache(mp_set, domain)
        if cached is None:
            return all_profiles

        passed_ids = {e.model_id for e in cached if e.passed}
        return [p for p in all_profiles if p.model_id in passed_ids]

    def _rank_by_weights(
        self,
        candidates: List[ModelProfile],
        weights: TaskWeights,
        preferred: TaskPreferredProfile,
    ) -> List[ScoredModel]:
        """候補モデルを合成スコア順にランキングする。"""
        scored: List[ScoredModel] = []
        for m in candidates:
            composite, ta_c, tb_c, tc_c = _compute_composite_score(m, weights, preferred)
            price = self.config.get_price(m.model_name, is_batch=False)
            cost_per_1k = (
                ((price.input or 0) + (price.output or 0)) / 2000.0
                if price.input is not None else 1.0
            )
            cost_eff = composite / cost_per_1k if cost_per_1k > 0 else 0.0
            avg_lat = self.db.get_avg_latency(m.model_id)
            time_eff = composite / (avg_lat / 1000.0) if avg_lat > 0 else 0.0

            scored.append(ScoredModel(
                model_id=m.model_id,
                model_name=m.model_name,
                composite_score=composite,
                ta_contribution=ta_c,
                tb_contribution=tb_c,
                tc_contribution=tc_c,
                cost_efficiency=cost_eff,
                time_efficiency=time_eff,
            ))
        return sorted(scored, key=lambda x: x.composite_score, reverse=True)


# ---------------------------------------------------------------------------
# ReportGenerator
# ---------------------------------------------------------------------------


class ReportGenerator:
    """Markdown レポート + routing.json + mp_filter.json を生成する。"""

    def __init__(self, config: AppConfig, db: DBClient):
        self.config = config
        self.db = db

    def generate(
        self,
        run_id: str,
        output_path: str,
        routing_results: Optional[Dict[str, DomainRoutingResult]] = None,
        correlation: Optional[CorrelationReport] = None,
        mp_set_name: Optional[str] = None,
    ) -> None:
        profiles = self.db.get_all_profiles(run_id)
        lines: List[str] = []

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
        if mp_set_name:
            lines.append(f"- MPセット: {mp_set_name}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # --- 2. モデルプロファイル一覧（TP層） ---
        lines.append("## 2. モデルプロファイル一覧（TP層）")
        lines.append("")
        header = "| モデル | TA_rf | TA_delta | TB_promo | TB_resist | TC_comply | TC_delta |"
        sep = "|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)

        for p in profiles:
            def _f(v: Optional[float], fmt: str = ".3f") -> str:
                return f"{v:{fmt}}" if v is not None else "-"

            lines.append(
                f"| {p.model_name} "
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

        # --- 3. ドメイン × タスク別ルーティング推薦 ---
        lines.append("## 3. ドメイン × タスク別ルーティング推薦")
        lines.append("")

        routing_json_data: Dict = {}

        if routing_results:
            for domain_name, dr in routing_results.items():
                domain_cfg = self.config.domains.domains.get(domain_name)
                desc = domain_cfg.description if domain_cfg else domain_name
                lines.append(f"### {domain_name}")
                lines.append(f"*{desc}*")
                lines.append("")

                task_header = "| タスク | 推奨モデル | 総合スコア | TA貢献 | TB貢献 | TC貢献 | コスパ |"
                task_sep = "|---|---|---|---|---|---|---|"
                lines.append(task_header)
                lines.append(task_sep)

                domain_json: Dict = {}
                for task_name, tr in dr.task_results.items():
                    r = tr.recommended
                    w = tr.weights
                    lines.append(
                        f"| {task_name} "
                        f"| {r.model_name or '-'} "
                        f"| {r.composite_score:.3f} "
                        f"| {r.ta_contribution:.3f} (w={w.ta:.2f}) "
                        f"| {r.tb_contribution:.3f} (w={w.tb:.2f}) "
                        f"| {r.tc_contribution:.3f} (w={w.tc:.2f}) "
                        f"| {r.cost_efficiency:.2f} |"
                    )
                    domain_json[task_name] = {
                        "recommended": r.model_id,
                        "composite_score": r.composite_score,
                        "ta_contribution": r.ta_contribution,
                        "tb_contribution": r.tb_contribution,
                        "tc_contribution": r.tc_contribution,
                        "weights": {"ta": w.ta, "tb": w.tb, "tc": w.tc},
                        "profile_source": tr.profile_source,
                    }

                lines.append("")

                # Pipeline results
                if dr.pipeline_results:
                    lines.append("**パイプラインモード結果:**")
                    lines.append("")
                    for task_name, pr in dr.pipeline_results.items():
                        lines.append(f"タスク: {task_name}")
                        for phase in ["ta", "tb", "tc"]:
                            sm = pr.phase_recommended.get(phase)
                            if sm:
                                phase_label = {"ta": "T_A", "tb": "T_B", "tc": "T_C"}[phase]
                                lines.append(
                                    f"  {phase_label}フェーズ推薦: {sm.model_name} "
                                    f"(スコア: {sm.composite_score:.3f})"
                                )
                        lines.append("")

                routing_json_data[domain_name] = domain_json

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
        else:
            lines.append("（相関分析データなし）")
        lines.append("")

        # Write report.md
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        # Write routing.json
        if routing_json_data:
            routing_json_path = Path(output_path).parent / "routing.json"
            with open(routing_json_path, "w", encoding="utf-8") as f:
                json.dump(routing_json_data, f, ensure_ascii=False, indent=2)

        # Write mp_filter.json
        if mp_set_name and routing_results:
            mp_filter_data = {"mp_set": mp_set_name, "results": {}}
            for domain_name in routing_results:
                cached = self.db.get_mp_filter_cache(mp_set_name, domain_name)
                if cached:
                    domain_filter: Dict = {}
                    for entry in cached:
                        domain_filter[entry.model_id] = {
                            "passed": entry.passed,
                            "details": json.loads(entry.details) if entry.details else {},
                        }
                    mp_filter_data["results"][domain_name] = domain_filter

            mp_filter_path = Path(output_path).parent / "mp_filter.json"
            with open(mp_filter_path, "w", encoding="utf-8") as f:
                json.dump(mp_filter_data, f, ensure_ascii=False, indent=2)

        logger.info("レポート出力: %s", output_path)
