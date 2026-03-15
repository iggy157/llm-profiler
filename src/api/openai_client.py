"""OpenAI APIクライアント"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import List, Optional

import openai

from src.api.base import (
    APIError,
    APIErrorType,
    BaseClient,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
)
from src.utils.config_loader import ModelConfig, SettingsConfig


class OpenAIClient(BaseClient):
    def __init__(self, model_config: ModelConfig, settings: SettingsConfig):
        super().__init__(model_config, settings)
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("環境変数 OPENAI_API_KEY が設定されていません")
        self.client = openai.AsyncOpenAI(api_key=api_key)

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        kwargs: dict = {
            "model": request.model_name,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        # Thinking budget 制御（OpenAI reasoning モデル用）
        thinking_cfg = self.settings.thinking
        if thinking_cfg.enabled:
            kwargs["reasoning"] = {"effort": "low"}
            kwargs["max_completion_tokens"] = (
                request.max_tokens + thinking_cfg.budget_tokens
            )
            kwargs.pop("max_tokens", None)

        try:
            start = time.monotonic()
            response = await self.client.chat.completions.create(**kwargs)
            latency_ms = int((time.monotonic() - start) * 1000)
        except openai.RateLimitError as e:
            raise self._classify_error(e, status_code=429)
        except openai.APITimeoutError as e:
            raise self._classify_error(e, status_code=408)
        except openai.AuthenticationError as e:
            raise self._classify_error(e, status_code=401)
        except openai.BadRequestError as e:
            raise self._classify_error(e, status_code=400)
        except openai.APIStatusError as e:
            raise self._classify_error(e, status_code=e.status_code)

        choice = response.choices[0]
        usage = response.usage
        return CompletionResponse(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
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

        # JSONL形式のバッチファイルを作成
        lines = []
        for req in requests:
            messages = [{"role": m.role, "content": m.content} for m in req.messages]
            line = {
                "custom_id": req.request_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": req.model_name,
                    "messages": messages,
                    "temperature": req.temperature,
                    "max_tokens": req.max_tokens,
                },
            }
            lines.append(json.dumps(line, ensure_ascii=False))
        jsonl_content = "\n".join(lines)

        # ファイルアップロード
        batch_file = await self.client.files.create(
            file=jsonl_content.encode("utf-8"),
            purpose="batch",
        )

        # バッチジョブ作成
        batch_job = await self.client.batches.create(
            input_file_id=batch_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )

        # ポーリング
        interval = self.settings.execution.batch_check_interval_sec
        timeout = self.settings.execution.batch_timeout_sec
        elapsed = 0
        while elapsed < timeout:
            batch_status = await self.client.batches.retrieve(batch_job.id)
            if batch_status.status == "completed":
                break
            if batch_status.status in ("failed", "cancelled", "expired"):
                raise APIError(
                    error_type=APIErrorType.SERVER_ERROR,
                    message=f"バッチジョブが失敗しました: status={batch_status.status}",
                    status_code=None,
                    retryable=False,
                )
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
        output_file_id = batch_status.output_file_id
        result_content = await self.client.files.content(output_file_id)
        result_text = result_content.text

        # パース
        results_by_id: dict = {}
        for line in result_text.strip().split("\n"):
            if not line.strip():
                continue
            item = json.loads(line)
            results_by_id[item["custom_id"]] = item

        # 元の順序で返す
        responses: List[CompletionResponse] = []
        for req in requests:
            item = results_by_id.get(req.request_id)
            if item is None or item.get("error"):
                responses.append(
                    CompletionResponse(
                        content="",
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency_ms=0,
                        raw_response=item or {},
                        model_name=req.model_name,
                    )
                )
                continue
            body = item["response"]["body"]
            choice = body["choices"][0]
            usage = body.get("usage", {})
            responses.append(
                CompletionResponse(
                    content=choice["message"]["content"],
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    total_tokens=usage.get("total_tokens", 0),
                    latency_ms=0,
                    raw_response=body,
                    model_name=body.get("model", req.model_name),
                )
            )
        return responses

    def _classify_error(
        self, e: Exception, status_code: Optional[int] = None
    ) -> APIError:
        if isinstance(e, openai.RateLimitError):
            return APIError(
                error_type=APIErrorType.RATE_LIMIT,
                message=str(e),
                status_code=429,
                retryable=True,
            )
        if isinstance(e, openai.APITimeoutError):
            return APIError(
                error_type=APIErrorType.TIMEOUT,
                message=str(e),
                status_code=status_code,
                retryable=True,
            )
        if isinstance(e, openai.AuthenticationError):
            return APIError(
                error_type=APIErrorType.AUTH_ERROR,
                message=str(e),
                status_code=401,
                retryable=False,
            )
        if isinstance(e, openai.BadRequestError):
            return APIError(
                error_type=APIErrorType.INVALID_REQUEST,
                message=str(e),
                status_code=400,
                retryable=False,
            )
        if isinstance(e, openai.APIStatusError):
            sc = getattr(e, "status_code", status_code)
            if sc and 500 <= sc < 600:
                return APIError(
                    error_type=APIErrorType.SERVER_ERROR,
                    message=str(e),
                    status_code=sc,
                    retryable=True,
                )
        return super()._classify_error(e, status_code)
