"""バッチ処理エンジン ファクトリ"""

from __future__ import annotations

import logging
from typing import Union

from src.api.base import BaseClient
from src.batch.batch_engine import BatchEngine, ExecutionResult
from src.batch.sequential_engine import SequentialEngine
from src.utils.config_loader import ModelConfig, SettingsConfig

logger = logging.getLogger("llm_profiler")

BaseEngine = Union[BatchEngine, SequentialEngine]


def get_engine(
    model_config: ModelConfig,
    settings: SettingsConfig,
    client: BaseClient,
) -> BaseEngine:
    """
    model_config と settings の組み合わせに応じて適切なエンジンを返す。

    | settings.batch | model.supports_batch | Engine           | 警告 |
    |----------------|----------------------|------------------|------|
    | true           | true                 | BatchEngine      | なし |
    | true           | false                | SequentialEngine | あり |
    | false          | true                 | SequentialEngine | なし |
    | false          | false                | SequentialEngine | なし |
    """
    if settings.execution.batch and model_config.supports_batch:
        return BatchEngine(client, settings)

    if settings.execution.batch and not model_config.supports_batch:
        logger.warning(
            "batch=trueが指定されましたが、モデル '%s' はバッチAPIに非対応のため"
            "逐次処理で実行します",
            model_config.id,
        )

    return SequentialEngine(client, settings)


__all__ = [
    "get_engine",
    "BatchEngine",
    "SequentialEngine",
    "ExecutionResult",
    "BaseEngine",
]
