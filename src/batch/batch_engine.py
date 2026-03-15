"""バッチAPI使用版エンジン"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from src.api.base import (
    APIError,
    APIErrorType,
    BaseClient,
    CompletionRequest,
    CompletionResponse,
)
from src.utils.config_loader import SettingsConfig

logger = logging.getLogger("llm_profiler")

# プロバイダーごとのバッチサイズ上限
BATCH_SIZE_LIMITS = {
    "openai": 50_000,
    "anthropic": 10_000,
}


@dataclass
class ExecutionResult:
    request_id: str
    response: Optional[CompletionResponse]
    error: Optional[APIError]
    attempts: int


class BatchEngine:
    """バッチAPIを使って一括送信するエンジン。"""

    def __init__(self, client: BaseClient, settings: SettingsConfig):
        self.client = client
        self.settings = settings
        self._max_batch_size = BATCH_SIZE_LIMITS.get(
            client.model_config.provider, 10_000
        )

    async def execute(
        self, requests: List[CompletionRequest]
    ) -> List[ExecutionResult]:
        """
        バッチAPIで一括送信し、request_id順で結果を返す。
        個別リクエスト失敗は ExecutionResult.error に格納。
        バッチ全体の障害は例外を raise する。
        """
        if not requests:
            return []

        # チャンク分割
        chunks = [
            requests[i : i + self._max_batch_size]
            for i in range(0, len(requests), self._max_batch_size)
        ]

        all_responses: List[CompletionResponse] = []
        for chunk_idx, chunk in enumerate(chunks):
            logger.info(
                "バッチ %d/%d 送信中 (%d リクエスト)",
                chunk_idx + 1,
                len(chunks),
                len(chunk),
            )
            try:
                responses = await self.client.complete_batch(chunk)
                all_responses.extend(responses)
            except APIError as e:
                if e.error_type == APIErrorType.AUTH_ERROR:
                    raise
                logger.error(
                    "バッチジョブ全体が失敗しました: %s (シーケンシャルでのリトライを推奨)",
                    e.message,
                )
                raise

        # request_id でマッピングして元の順序で返す
        response_map: dict[str, CompletionResponse] = {}
        for req, resp in zip(requests, all_responses):
            response_map[req.request_id] = resp

        results: List[ExecutionResult] = []
        for req in requests:
            resp = response_map.get(req.request_id)
            if resp is not None:
                results.append(
                    ExecutionResult(
                        request_id=req.request_id,
                        response=resp,
                        error=None,
                        attempts=1,
                    )
                )
            else:
                results.append(
                    ExecutionResult(
                        request_id=req.request_id,
                        response=None,
                        error=APIError(
                            error_type=APIErrorType.SERVER_ERROR,
                            message="バッチ内で個別リクエストが失敗しました",
                            status_code=None,
                            retryable=False,
                        ),
                        attempts=1,
                    )
                )

        return results
