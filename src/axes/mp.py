"""MP層（Model Performance Layer）"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml

from src.utils.config_loader import AppConfig, ModelConfig

logger = logging.getLogger("llm_profiler")

# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------

MP_AXES = ["m1", "m2", "m3", "m4"]
SCORE_KEYS = {"m1": "m1_gpqa", "m2": "m2_ifbench", "m3": "m3_simpleqa", "m4": "m4_aalcr"}


@dataclass
class ModelMPScore:
    model_id: str
    m1: Optional[float]
    m2: Optional[float]
    m3: Optional[float]
    m4: Optional[float]


@dataclass
class DomainFilterResult:
    domain: str
    passed: List[str]
    failed: List[str]
    details: Dict[str, Dict[str, bool]]


@dataclass
class MPResult:
    scores: List[ModelMPScore]
    domain_results: Dict[str, DomainFilterResult]
    has_null_scores: bool


# ---------------------------------------------------------------------------
# MPLayer
# ---------------------------------------------------------------------------


class MPLayer:
    """scores.yaml からMPスコアを読み込み、ドメイン別閾値でフィルタする。"""

    def __init__(self, config: AppConfig):
        self.config = config
        self._scores_data: Dict[str, dict] = {}
        self._mp_result: Optional[MPResult] = None

    def run(self, target_models: List[ModelConfig]) -> MPResult:
        """
        scores.yaml からスコアを読み込み、全有効ドメインの閾値チェックを実行する。
        """
        # scores.yaml 読み込み
        scores_raw = self._load_scores()
        self._scores_data = scores_raw

        # 各モデルのスコアを取得
        model_scores: List[ModelMPScore] = []
        has_null = False

        for model in target_models:
            score_entry = scores_raw.get(model.model_name)
            if score_entry is None:
                logger.warning(
                    "model_name '%s' のMPスコアがscores.yamlに見つかりません。"
                    "全軸nullとして扱います",
                    model.model_name,
                )
                model_scores.append(
                    ModelMPScore(model_id=model.id, m1=None, m2=None, m3=None, m4=None)
                )
                has_null = True
                continue

            m1 = score_entry.get("m1_gpqa")
            m2 = score_entry.get("m2_ifbench")
            m3 = score_entry.get("m3_simpleqa")
            m4 = score_entry.get("m4_aalcr")

            if any(v is None for v in [m1, m2, m3, m4]):
                has_null = True

            model_scores.append(
                ModelMPScore(model_id=model.id, m1=m1, m2=m2, m3=m3, m4=m4)
            )

        # ドメイン別閾値フィルタ
        thresholds = self.config.axes.mp.thresholds
        domain_results: Dict[str, DomainFilterResult] = {}

        score_map = {s.model_id: s for s in model_scores}

        for domain, domain_thresholds in thresholds.items():
            passed: List[str] = []
            failed: List[str] = []
            details: Dict[str, Dict[str, bool]] = {}

            for model in target_models:
                ms = score_map[model.id]
                model_detail: Dict[str, bool] = {}
                pass_all = True

                for axis in MP_AXES:
                    threshold = domain_thresholds.get(axis)
                    score_val = getattr(ms, axis)

                    if threshold is None:
                        # 閾値未設定 = 制約なし → パス
                        model_detail[axis] = True
                        continue

                    if score_val is None:
                        # nullスコア → 閾値未達扱い
                        model_detail[axis] = False
                        pass_all = False
                    elif score_val < threshold:
                        model_detail[axis] = False
                        pass_all = False
                    else:
                        model_detail[axis] = True

                details[model.id] = model_detail
                if pass_all:
                    passed.append(model.id)
                else:
                    failed.append(model.id)

            domain_results[domain] = DomainFilterResult(
                domain=domain, passed=passed, failed=failed, details=details
            )

        self._mp_result = MPResult(
            scores=model_scores,
            domain_results=domain_results,
            has_null_scores=has_null,
        )

        # ログ出力
        for domain, dr in domain_results.items():
            logger.info(
                "MP閾値フィルタ [%s]: 通過=%d, 未達=%d",
                domain,
                len(dr.passed),
                len(dr.failed),
            )

        if has_null:
            logger.warning("一部モデルのMPスコアにnullが含まれています")

        return self._mp_result

    def get_passed_models(self, domain: str) -> List[ModelConfig]:
        """特定ドメインで閾値を全て通過したモデルを返す。"""
        if self._mp_result is None:
            raise RuntimeError("run() を先に呼び出してください")

        dr = self._mp_result.domain_results.get(domain)
        if dr is None:
            logger.warning("ドメイン '%s' の閾値設定がありません。全モデルを返します", domain)
            return self.config.get_enabled_models()

        passed_ids = set(dr.passed)
        return [m for m in self.config.get_enabled_models() if m.id in passed_ids]

    def _load_scores(self) -> Dict[str, dict]:
        """data/mp_scores/scores.yaml を読み込む。"""
        scores_path = "data/mp_scores/scores.yaml"
        with open(scores_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("scores", {})
