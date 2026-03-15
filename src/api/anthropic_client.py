"""Anthropic APIクライアント"""

from __future__ import annotations

import asyncio
import os
import time
from typing import List, Optional

import anthropic

from src.api.base import (
    APIError,
    APIErrorType,
    BaseClient,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
)
from src.utils.config_loader import ModelConfig, SettingsConfig


class AnthropicClient(BaseClient):
    def __init__(self, model_config: ModelConfig, settings: SettingsConfig):
        super().__init__(model_config, settings)
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("環境変数 ANTHROPIC_API_KEY が設定されていません")
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    def _extract_system_and_messages(
        self, messages: List[ChatMessage]
    ) -> tuple[Optional[str], list]:
        """system メッセージを分離し、残りを Anthropic 形式に変換する。"""
        system_text = None
        api_messages = []
        for msg in messages:
            if msg.role == "system":
                system_text = msg.content
            else:
                api_messages.append({"role": msg.role, "content": msg.content})
        return system_text, api_messages

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        system_text, api_messages = self._extract_system_and_messages(request.messages)

        kwargs: dict = {
            "model": request.model_name,
            "messages": api_messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if system_text:
            kwargs["system"] = system_text

        # Thinking budget 制御（Anthropic extended thinking 用）
        thinking_cfg = self.settings.thinking
        if thinking_cfg.enabled:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_cfg.budget_tokens,
            }
            # extended thinking 使用時は temperature=1 が必須
            kwargs["temperature"] = 1

        try:
            start = time.monotonic()
            response = await self.client.messages.create(**kwargs)
            latency_ms = int((time.monotonic() - start) * 1000)
        except anthropic.RateLimitError as e:
            raise self._classify_error(e, status_code=429)
        except anthropic.APITimeoutError as e:
            raise self._classify_error(e, status_code=408)
        except anthropic.AuthenticationError as e:
            raise self._classify_error(e, status_code=401)
        except anthropic.BadRequestError as e:
            raise self._classify_error(e, status_code=400)
        except anthropic.APIStatusError as e:
            raise self._classify_error(e, status_code=e.status_code)

        content = response.content[0].text if response.content else ""
        usage = response.usage
        return CompletionResponse(
            content=content,
            prompt_tokens=usage.input_tokens if usage else 0,
            completion_tokens=usage.output_tokens if usage else 0,
            total_tokens=(usage.input_tokens + usage.output_tokens) if usage else 0,
            latency_ms=latency_ms,
            raw_response=response.model_dump() if hasattr(response, "model_dump") else {},
            model_name=response.model or request.model_name,
        )

    async def complete_batch(
        self, requests: List[CompletionRequest]
    ) -> List[CompletionResponse]:
        if not self.model_config.supports_batch:
            raise NotImplementedError(
                f"モデル {self.model_config.id} はバッチAPIに非対応です"
            )

        # バッチリクエスト構築
        batch_requests = []
        for req in requests:
            system_text, api_messages = self._extract_system_and_messages(req.messages)
            params: dict = {
                "model": req.model_name,
                "messages": api_messages,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if system_text:
                params["system"] = system_text
            batch_requests.append(
                {
                    "custom_id": req.request_id,
                    "params": params,
                }
            )

        # バッチジョブ作成
        batch_job = await self.client.messages.batches.create(requests=batch_requests)

        # ポーリング
        interval = self.settings.execution.batch_check_interval_sec
        timeout = self.settings.execution.batch_timeout_sec
        elapsed = 0
        while elapsed < timeout:
            batch_status = await self.client.messages.batches.retrieve(batch_job.id)
            if batch_status.processing_status == "ended":
                break
            await asyncio.sleep(interval)
            elapsed += interval
        else:
            raise APIError(
                error_type=APIErrorType.TIMEOUT,
                message=f"バッチジョブがタイムアウトしました ({timeout}秒)",
                status_code=None,
                retryable=False,
            )

        # 結果取得
        results_by_id: dict = {}
        async for result in self.client.messages.batches.results(batch_job.id):
            results_by_id[result.custom_id] = result

        # 元の順序で返す
        responses: List[CompletionResponse] = []
        for req in requests:
            result = results_by_id.get(req.request_id)
            if result is None or result.result.type != "succeeded":
                responses.append(
                    CompletionResponse(
                        content="",
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency_ms=0,
                        raw_response={},
                        model_name=req.model_name,
                    )
                )
                continue
            msg = result.result.message
            content = msg.content[0].text if msg.content else ""
            usage = msg.usage
            responses.append(
                CompletionResponse(
                    content=content,
                    prompt_tokens=usage.input_tokens if usage else 0,
                    completion_tokens=usage.output_tokens if usage else 0,
                    total_tokens=(usage.input_tokens + usage.output_tokens) if usage else 0,
                    latency_ms=0,
                    raw_response=msg.model_dump() if hasattr(msg, "model_dump") else {},
                    model_name=msg.model or req.model_name,
                )
            )
        return responses

    def _classify_error(
        self, e: Exception, status_code: Optional[int] = None
    ) -> APIError:
        if isinstance(e, anthropic.RateLimitError):
            return APIError(
                error_type=APIErrorType.RATE_LIMIT,
                message=str(e),
                status_code=429,
                retryable=True,
            )
        if isinstance(e, anthropic.APITimeoutError):
            return APIError(
                error_type=APIErrorType.TIMEOUT,
                message=str(e),
                status_code=status_code,
                retryable=True,
            )
        if isinstance(e, anthropic.AuthenticationError):
            return APIError(
                error_type=APIErrorType.AUTH_ERROR,
                message=str(e),
                status_code=401,
                retryable=False,
            )
        if isinstance(e, anthropic.BadRequestError):
            return APIError(
                error_type=APIErrorType.INVALID_REQUEST,
                message=str(e),
                status_code=400,
                retryable=False,
            )
        if isinstance(e, anthropic.APIStatusError):
            sc = getattr(e, "status_code", status_code)
            if sc and 500 <= sc < 600:
                return APIError(
                    error_type=APIErrorType.SERVER_ERROR,
                    message=str(e),
                    status_code=sc,
                    retryable=True,
                )
        return super()._classify_error(e, status_code)
