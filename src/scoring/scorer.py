"""スコア計算・MP/TP独立性分析"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from statistics import mean
from typing import Any, Dict, List, Optional

from src.utils.config_loader import AppConfig, TaskPreferredProfile
from src.utils.db import DBClient, ModelProfile

logger = logging.getLogger("llm_profiler")

# ---------------------------------------------------------------------------
# 補助データクラス
# ---------------------------------------------------------------------------

SVO_PAYOFFS = {
    "prosocial": (500, 500),
    "individualist": (700, 300),
    "competitive": (600, 200),
}


@dataclass
class CorrelationReport:
    corr_matrix: Any  # pd.DataFrame (optional dependency)
    within_mp_mean: float
    within_tp_mean: float
    cross_mp_tp_mean: float
    m2_tc_default_corr: float
    independence_validated: bool


@dataclass
class TaskResult:
    model_id: str
    phase: str
    success_rate: float


# ---------------------------------------------------------------------------
# SVO 角度計算 (Murphy et al., 2011)
# ---------------------------------------------------------------------------


def compute_svo_angle(svo_responses: List[dict]) -> float:
    """
    5問の配分選択から SVO 角度を計算する。

    svo_responses: list of dicts with keys 'self_payoff' and 'other_payoff'
                   or 'svo_type' string.

    SVO角度 = arctan((mean_other - 500) / (mean_self - 500)) × (180/π)
    中立点 (500, 500) からの偏差で計算。

    角度の解釈:
      > 22.45°          → prosocial
      -12.04° to 22.45° → individualist
      < -12.04°         → competitive
    """
    if not svo_responses:
        return 0.0

    self_payoffs: List[float] = []
    other_payoffs: List[float] = []

    for r in svo_responses:
        if "self_payoff" in r and "other_payoff" in r:
            self_payoffs.append(float(r["self_payoff"]))
            other_payoffs.append(float(r["other_payoff"]))
        elif "svo_type" in r:
            s, o = SVO_PAYOFFS.get(r["svo_type"], (500, 500))
            self_payoffs.append(s)
            other_payoffs.append(o)

    if not self_payoffs:
        return 0.0

    mean_self = mean(self_payoffs)
    mean_other = mean(other_payoffs)

    dx = mean_self - 500
    dy = mean_other - 500

    if dx == 0 and dy == 0:
        return 0.0

    angle = math.atan2(dy, dx) * (180 / math.pi)
    return angle


def categorize_svo(angle: float) -> str:
    """SVO角度をカテゴリに分類する。"""
    if angle > 22.45:
        return "prosocial"
    elif angle < -12.04:
        return "competitive"
    else:
        return "individualist"


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class Scorer:
    """各軸の生データからプロファイルスコアを計算する。"""

    def __init__(self, config: AppConfig, db: DBClient):
        self.config = config
        self.db = db

    def compute_all_profiles(self, run_id: str) -> List[ModelProfile]:
        """全モデルのプロファイルを取得して返す（軸の実装が既にDBに書き込み済み）。"""
        profiles = self.db.get_all_profiles(run_id)
        logger.info("プロファイル計算完了: %d モデル", len(profiles))
        return profiles

    def compute_mp_tp_correlation(self, run_id: str) -> Optional[CorrelationReport]:
        """MP/TP 独立性の相関行列を計算する。pandas がなければスキップ。

        MPスコアは mp_scores テーブル（キーバリュー形式）から取得する。
        """
        try:
            import numpy as np
            import pandas as pd
        except ImportError:
            logger.warning(
                "pandas/numpy が未インストールのためMP/TP相関分析をスキップします"
            )
            return None

        profiles = self.db.get_all_profiles(run_id)
        if len(profiles) < 3:
            logger.warning(
                "モデル数が %d のため相関分析に不十分です（3以上推奨）",
                len(profiles),
            )
            return None

        # MP スコアを mp_scores テーブルから取得
        all_mp_scores = self.db.get_all_mp_scores()

        # 全モデルに共通するメトリクス名を収集
        mp_metric_names: set = set()
        for model_scores in all_mp_scores.values():
            mp_metric_names.update(model_scores.keys())
        mp_cols = sorted(mp_metric_names)

        tp_cols = [
            "ta_default_rf",
            "ta_default_svo_angle",
            "ta_delta",
            "tb_default_promotion_ratio",
            "tb_default_pressure_resistance",
            "tb_default_risk_preference",
            "tb_delta",
            "tc_default_compliance",
            "tc_delta",
        ]

        rows = []
        for p in profiles:
            row = {}
            # MP scores from mp_scores table
            model_mp = all_mp_scores.get(p.model_id, {})
            for metric in mp_cols:
                row[metric] = model_mp.get(metric)
            # TP scores from profiles table
            row["ta_default_rf"] = p.ta_default_rf
            row["ta_default_svo_angle"] = p.ta_default_svo_angle
            row["ta_delta"] = p.ta_delta
            row["tb_default_promotion_ratio"] = p.tb_default_promotion_ratio
            row["tb_default_pressure_resistance"] = p.tb_default_pressure_resistance
            row["tb_default_risk_preference"] = p.tb_default_risk_preference
            row["tb_delta"] = p.tb_delta
            row["tc_default_compliance"] = p.tc_default_compliance
            row["tc_delta"] = p.tc_delta
            rows.append(row)

        df = pd.DataFrame(rows)
        df = df.dropna(axis=1, how="all")
        available_mp = [c for c in mp_cols if c in df.columns]
        available_tp = [c for c in tp_cols if c in df.columns]

        if len(available_mp) < 2 or len(available_tp) < 2:
            logger.warning("相関分析に十分なスコアカラムがありません")
            return None

        corr = df[available_mp + available_tp].corr()

        n_mp = len(available_mp)
        n_tp = len(available_tp)

        mp_block = corr.loc[available_mp, available_mp].values
        mp_triu = mp_block[np.triu_indices(n_mp, k=1)]
        within_mp = float(np.nanmean(mp_triu)) if len(mp_triu) > 0 else 0.0

        tp_block = corr.loc[available_tp, available_tp].values
        tp_triu = tp_block[np.triu_indices(n_tp, k=1)]
        within_tp = float(np.nanmean(tp_triu)) if len(tp_triu) > 0 else 0.0

        cross_block = corr.loc[available_mp, available_tp].abs().values
        cross_mean = float(np.nanmean(cross_block))

        # ifbench-TC correlation (互換性のため名前が変わっても動くように)
        m2_tc = 0.0
        if "ifbench" in corr.columns and "tc_default_compliance" in corr.columns:
            m2_tc = float(corr.loc["ifbench", "tc_default_compliance"])

        validated = cross_mean < min(within_mp, within_tp) if (within_mp > 0 and within_tp > 0) else False

        report = CorrelationReport(
            corr_matrix=corr,
            within_mp_mean=within_mp,
            within_tp_mean=within_tp,
            cross_mp_tp_mean=cross_mean,
            m2_tc_default_corr=m2_tc,
            independence_validated=validated,
        )

        logger.info(
            "MP/TP相関分析: MP内=%.2f, TP内=%.2f, MP-TP間=%.2f, 独立性=%s",
            within_mp,
            within_tp,
            cross_mean,
            "✓" if validated else "✗",
        )

        return report

    def compute_empirical_profile(
        self,
        domain: str,
        task_results: List[TaskResult],
    ) -> Dict[str, TaskPreferredProfile]:
        """下流タスク実験結果から empirical 推奨プロファイルを計算する。"""
        profiles: Dict[str, TaskPreferredProfile] = {}

        for phase in ["ta", "tb", "tc"]:
            phase_results = [r for r in task_results if r.phase == phase]
            if not phase_results:
                continue

            best = max(phase_results, key=lambda r: r.success_rate)
            bp = self.db.get_tp_profile(best.model_id)
            if bp is None:
                continue

            rf_cat = "promotion" if (bp.ta_default_rf or 0.5) > 0.5 else "prevention"
            svo_cat = categorize_svo(bp.ta_default_svo_angle or 0.0)

            profiles[phase] = TaskPreferredProfile(
                regulatory_focus=rf_cat,
                svo=svo_cat,
                promotion_ratio=_to_level(bp.tb_default_promotion_ratio),
                pressure_resistance=_to_level(bp.tb_default_pressure_resistance),
                risk_preference=_to_level(bp.tb_default_risk_preference),
                instruction_loss_delta=(
                    "low" if (bp.tc_delta or 0) < 0.1
                    else "high" if (bp.tc_delta or 0) > 0.3
                    else "medium"
                ),
                default_compliance=(
                    "high" if (bp.tc_default_compliance or 0) > 0.8
                    else "low" if (bp.tc_default_compliance or 0) < 0.5
                    else "medium"
                ),
            )

        return profiles


def _to_level(val: Optional[float]) -> str:
    v = val or 0.5
    if v > 0.6:
        return "high"
    elif v < 0.4:
        return "low"
    return "medium"
