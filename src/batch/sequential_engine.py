"""非同期逐次処理版エンジン"""

from __future__ import annotations

import asyncio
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


@dataclass
class ExecutionResult:
    request_id: str
    response: Optional[CompletionResponse]
    error: Optional[APIError]
    attempts: int


class SequentialEngine:
    """asyncio.Semaphore で同時実行数を制限しながら非同期並列実行するエンジン。"""

    def __init__(self, client: BaseClient, settings: SettingsConfig):
        self.client = client
        self.settings = settings

    async def execute(
        self, requests: List[CompletionRequest]
    ) -> List[ExecutionResult]:
        """
        全リクエストを非同期で並列実行し、元の順序で結果を返す。
        個別リクエスト失敗は ExecutionResult.error に格納。
        認証エラーのみ例外を raise する。
        """
        if not requests:
            return []

        semaphore = asyncio.Semaphore(
            self.settings.execution.max_concurrent_requests
        )
        tasks = [self._execute_one(req, semaphore) for req in requests]
        results = await asyncio.gather(*tasks)
        return list(results)

    async def _execute_one(
        self, request: CompletionRequest, semaphore: asyncio.Semaphore
    ) -> ExecutionResult:
        async with semaphore:
            return await self._call_with_retry(request)

    async def _call_with_retry(self, request: CompletionRequest) -> ExecutionResult:
        max_retries = self.settings.retry.max_retries
        retry_delay = self.settings.retry.retry_delay_sec

        for attempt in range(max_retries + 1):
            try:
                response = await self.client.complete(request)
                return ExecutionResult(
                    request_id=request.request_id,
                    response=response,
                    error=None,
                    attempts=attempt + 1,
                )
            except APIError as e:
                if e.error_type == APIErrorType.AUTH_ERROR:
                    raise
                if not e.retryable or attempt == max_retries:
                    logger.warning(
                        "リクエスト %s が失敗しました (attempt=%d): %s",
                        request.request_id,
                        attempt + 1,
                        e.message,
                    )
                    return ExecutionResult(
                        request_id=request.request_id,
                        response=None,
                        error=e,
                        attempts=attempt + 1,
                    )
                wait = retry_delay * (2**attempt)
                logger.warning(
                    "リクエスト %s リトライ %d/%d (%s), %d秒待機",
                    request.request_id,
                    attempt + 1,
                    max_retries,
                    e.error_type.value,
                    wait,
                )
                await asyncio.sleep(wait)

        # ここには到達しないが安全のため
        return ExecutionResult(
            request_id=request.request_id,
            response=None,
            error=APIError(
                error_type=APIErrorType.SERVER_ERROR,
                message="max retries exceeded",
                status_code=None,
                retryable=False,
            ),
            attempts=max_retries + 1,
        )
