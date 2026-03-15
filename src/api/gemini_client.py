"""Gemini APIクライアント（google-genai SDK / Vertex AI 対応）"""

from __future__ import annotations

import os
import time
from typing import List, Optional

from google import genai
from google.genai import types

from src.api.base import (
    APIError,
    APIErrorType,
    BaseClient,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
)
from src.utils.config_loader import ModelConfig, SettingsConfig


class GeminiClient(BaseClient):
    def __init__(self, model_config: ModelConfig, settings: SettingsConfig):
        super().__init__(model_config, settings)

        if model_config.vertex_ai:
            # Vertex AI: GOOGLE_APPLICATION_CREDENTIALS で認証
            creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            if not creds_path:
                raise EnvironmentError(
                    "環境変数 GOOGLE_APPLICATION_CREDENTIALS が設定されていません "
                    "(vertex_ai=true のモデルに必要)"
                )
            self.client = genai.Client(vertexai=True)
        else:
            # API Key 方式
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "環境変数 GEMINI_API_KEY が設定されていません"
                )
            self.client = genai.Client(api_key=api_key)

    def _build_contents(
        self, messages: List[ChatMessage]
    ) -> tuple[Optional[str], list]:
        """system メッセージを分離し、contents リストを構築する。"""
        system_instruction = None
        contents = []
        for msg in messages:
            if msg.role == "system":
                system_instruction = msg.content
            else:
                role = "user" if msg.role == "user" else "model"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(msg.content)],
                    )
                )
        return system_instruction, contents

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        system_instruction, contents = self._build_contents(request.messages)

        # Generation config
        gen_config: dict = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_tokens,
        }

        # Thinking budget 制御
        thinking_cfg = self.settings.thinking
        if thinking_cfg.enabled:
            gen_config["thinking_config"] = types.ThinkingConfig(
                thinking_budget=thinking_cfg.budget_tokens,
            )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            **gen_config,
        )

        try:
            start = time.monotonic()
            response = await self.client.aio.models.generate_content(
                model=self.model_config.model_name,
                contents=contents,
                config=config,
            )
            latency_ms = int((time.monotonic() - start) * 1000)
        except Exception as e:
            raise self._classify_error(e)

        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
        thoughts_tokens = getattr(usage, "thoughts_token_count", 0) or 0

        return CompletionResponse(
            content=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens + thoughts_tokens,
            total_tokens=prompt_tokens + completion_tokens + thoughts_tokens,
            latency_ms=latency_ms,
            raw_response={},
            model_name=request.model_name,
        )

    async def complete_batch(
        self, requests: List[CompletionRequest]
    ) -> List[CompletionResponse]:
        raise NotImplementedError(
            "Gemini does not support batch API. "
            "batch=true in settings.yaml will fall back to sequential processing."
        )

    def _classify_error(
        self, e: Exception, status_code: Optional[int] = None
    ) -> APIError:
        error_name = type(e).__name__
        error_msg = str(e)

        if "ResourceExhausted" in error_name or "429" in error_msg:
            return APIError(
                error_type=APIErrorType.RATE_LIMIT,
                message=error_msg,
                status_code=429,
                retryable=True,
            )
        if "DeadlineExceeded" in error_name or "timeout" in error_msg.lower():
            return APIError(
                error_type=APIErrorType.TIMEOUT,
                message=error_msg,
                status_code=None,
                retryable=True,
            )
        if "InternalServerError" in error_name or "500" in error_msg:
            return APIError(
                error_type=APIErrorType.SERVER_ERROR,
                message=error_msg,
                status_code=500,
                retryable=True,
            )
        if "PermissionDenied" in error_name or "403" in error_msg:
            return APIError(
                error_type=APIErrorType.AUTH_ERROR,
                message=error_msg,
                status_code=403,
                retryable=False,
            )
        return super()._classify_error(e, status_code)
