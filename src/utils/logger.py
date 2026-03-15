"""ロガー設定・コスト時間ログユーティリティ"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from statistics import mean as _mean
from typing import Dict, List, Optional


def setup_logger(name: str = "llm_profiler", level: str = "INFO") -> logging.Logger:
    """アプリケーション用ロガーを設定して返す。"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logger.level)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


logger = setup_logger()


# ---------------------------------------------------------------------------
# コスト・時間ログ データクラス (doc 13)
# ---------------------------------------------------------------------------


@dataclass
class CostTimeEntry:
    run_id: str
    model_id: str
    axis: str
    condition: str
    character_id: Optional[str]
    question_id: Optional[str]
    subtest: Optional[str]
    scenario_id: Optional[str]
    judge_model_id: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: int
    is_batch: bool
    timestamp: str


@dataclass
class CostTimeSummary:
    total_cost_usd: float
    total_latency_ms: int
    total_api_calls: int
    avg_latency_ms: float
    cost_by_model: Dict[str, float]
    cost_by_axis: Dict[str, float]
    latency_by_model: Dict[str, float]
    unknown_cost_calls: int
    batch_ratio: float


# ---------------------------------------------------------------------------
# コスト計算 (doc 13 Section 2)
# ---------------------------------------------------------------------------


def compute_cost(
    prompt_tokens: int,
    completion_tokens: int,
    model_name: str,
    is_batch: bool,
    costs_config: "CostsConfig",
) -> float:
    """APIコール1回分の推定コストを計算する。不明時は -1.0。"""
    from src.utils.config_loader import CostsConfig  # 遅延インポートで循環回避

    pricing = costs_config.pricing.get(
        costs_config.model_name_to_pricing_key.get(model_name, ""), None
    )
    if pricing is None or pricing.input is None:
        return -1.0

    input_price = pricing.batch_input if is_batch else pricing.input
    output_price = pricing.batch_output if is_batch else pricing.output

    if input_price is None or output_price is None:
        return -1.0

    return (prompt_tokens / 1_000_000 * input_price) + (
        completion_tokens / 1_000_000 * output_price
    )


# ---------------------------------------------------------------------------
# CostTimeLogger (doc 13 Section 1)
# ---------------------------------------------------------------------------


class CostTimeLogger:
    """コスト・時間ログの記録と集計。"""

    def __init__(self, config: "SettingsConfig", run_id: str):
        self.config = config
        self.run_id = run_id
        self._logs_dir = Path(config.output.logs_dir)
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._cost_path = self._logs_dir / f"{run_id}_cost_time.jsonl"
        self._warn_path = self._logs_dir / f"{run_id}_warnings.jsonl"

    def log_api_call(self, entry: CostTimeEntry) -> None:
        """results/logs/{run_id}_cost_time.jsonl に1行追記する。"""
        with open(self._cost_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    def log_warning(self, model_id: str, message: str) -> None:
        """results/logs/{run_id}_warnings.jsonl に1行追記する。"""
        entry = {
            "level": "WARNING",
            "run_id": self.run_id,
            "model_id": model_id,
            "message": message,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        with open(self._warn_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_summary(
        self,
        model_id: Optional[str] = None,
        axis: Optional[str] = None,
    ) -> CostTimeSummary:
        """JSONL を読み込んで集計する（フィルタ対応）。"""
        entries: List[CostTimeEntry] = []
        if not self._cost_path.exists():
            return CostTimeSummary(
                total_cost_usd=0,
                total_latency_ms=0,
                total_api_calls=0,
                avg_latency_ms=0,
                cost_by_model={},
                cost_by_axis={},
                latency_by_model={},
                unknown_cost_calls=0,
                batch_ratio=0,
            )

        with open(self._cost_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                e = CostTimeEntry(**d)
                if model_id and e.model_id != model_id:
                    continue
                if axis and e.axis != axis:
                    continue
                entries.append(e)

        if not entries:
            return CostTimeSummary(
                total_cost_usd=0,
                total_latency_ms=0,
                total_api_calls=0,
                avg_latency_ms=0,
                cost_by_model={},
                cost_by_axis={},
                latency_by_model={},
                unknown_cost_calls=0,
                batch_ratio=0,
            )

        valid_costs = [e.estimated_cost_usd for e in entries if e.estimated_cost_usd >= 0]
        model_ids = set(e.model_id for e in entries)
        axes = set(e.axis for e in entries)

        return CostTimeSummary(
            total_cost_usd=sum(valid_costs),
            total_latency_ms=sum(e.latency_ms for e in entries),
            total_api_calls=len(entries),
            avg_latency_ms=_mean([e.latency_ms for e in entries]),
            cost_by_model={
                mid: sum(
                    e.estimated_cost_usd
                    for e in entries
                    if e.model_id == mid and e.estimated_cost_usd >= 0
                )
                for mid in model_ids
            },
            cost_by_axis={
                ax: sum(
                    e.estimated_cost_usd
                    for e in entries
                    if e.axis == ax and e.estimated_cost_usd >= 0
                )
                for ax in axes
            },
            latency_by_model={
                mid: _mean([e.latency_ms for e in entries if e.model_id == mid])
                for mid in model_ids
            },
            unknown_cost_calls=sum(1 for e in entries if e.estimated_cost_usd < 0),
            batch_ratio=(
                sum(1 for e in entries if e.is_batch) / len(entries)
            ),
        )
