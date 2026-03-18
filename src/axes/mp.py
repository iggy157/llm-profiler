"""MP層（Model Performance Layer）— ジェネリックメトリクス照合"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml

from src.utils.config_loader import AppConfig, ModelConfig, MPSetConfig

logger = logging.getLogger("llm_profiler")

# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class DomainFilterResult:
    domain: str
    passed: List[str]
    failed: List[str]
    details: Dict[str, Dict[str, Optional[bool]]]  # model_id → metric → pass/fail/None


@dataclass
class MPResult:
    mp_set_name: str
    domain_results: Dict[str, DomainFilterResult]


# ---------------------------------------------------------------------------
# MPLayer
# ---------------------------------------------------------------------------


class MPLayer:
    """scores.yaml からMPスコアを読み込み、MPセットの閾値でフィルタする。"""

    def __init__(self, config: AppConfig):
        self.config = config
        self._scores_data: Dict[str, Dict[str, Optional[float]]] = {}

    def run(
        self, target_models: List[ModelConfig], mp_set_name: Optional[str] = None
    ) -> MPResult:
        """
        指定されたMPセットを使って全モデルのフィルタ結果を返す。
        APIコールなし。scores.yaml と mp_sets.yaml の照合のみ。
        """
        mp_set = self.config.get_mp_set(mp_set_name)
        all_scores = self._load_scores()
        self._scores_data = all_scores

        results: Dict[str, DomainFilterResult] = {}

        for domain, thresholds in mp_set.thresholds.items():
            passed: List[str] = []
            failed: List[str] = []
            details: Dict[str, Dict[str, Optional[bool]]] = {}

            for model in target_models:
                model_scores = all_scores.get(model.model_name, {})
                pass_all = True
                model_detail: Dict[str, Optional[bool]] = {}

                for metric, threshold in thresholds.items():
                    if threshold is None:
                        model_detail[metric] = None  # チェックなし
                        continue
                    value = model_scores.get(metric)
                    if value is None:
                        logger.warning(
                            "%s: '%s' スコア未取得。閾値未達として扱います",
                            model.id,
                            metric,
                        )
                        model_detail[metric] = False
                        pass_all = False
                    else:
                        model_detail[metric] = value >= threshold
                        if not model_detail[metric]:
                            pass_all = False

                details[model.id] = model_detail
                if pass_all:
                    passed.append(model.id)
                else:
                    failed.append(model.id)

            results[domain] = DomainFilterResult(
                domain=domain, passed=passed, failed=failed, details=details
            )

        mp_result = MPResult(
            mp_set_name=mp_set.name, domain_results=results
        )

        # ログ出力
        for domain, dr in results.items():
            logger.info(
                "MP閾値フィルタ [%s][%s]: 通過=%d, 未達=%d",
                mp_set.name,
                domain,
                len(dr.passed),
                len(dr.failed),
            )

        return mp_result

    def get_passed_models(
        self,
        domain: str,
        mp_set_name: Optional[str] = None,
        target_models: Optional[List[ModelConfig]] = None,
    ) -> List[ModelConfig]:
        """指定ドメイン・MPセットで通過したモデルリストを返す。"""
        models = target_models or self.config.get_enabled_models()
        mp_set = self.config.get_mp_set(mp_set_name)

        # ドメインの閾値が未定義なら全モデル通過
        if domain not in mp_set.thresholds:
            logger.warning(
                "ドメイン '%s' の閾値がMPセット '%s' に定義されていません。全モデルを返します",
                domain,
                mp_set.name,
            )
            return models

        result = self.run(models, mp_set_name)
        dr = result.domain_results.get(domain)
        if dr is None:
            return models

        passed_ids = set(dr.passed)
        return [m for m in models if m.id in passed_ids]

    def get_all_scores(self) -> Dict[str, Dict[str, Optional[float]]]:
        """読み込み済みのスコアデータを返す。未読み込みなら読み込む。"""
        if not self._scores_data:
            self._scores_data = self._load_scores()
        return self._scores_data

    def _load_scores(self) -> Dict[str, Dict[str, Optional[float]]]:
        """data/mp_scores/scores.yaml を読み込む。"""
        scores_path = "data/mp_scores/scores.yaml"
        with open(scores_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("scores", {})
