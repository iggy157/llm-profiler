"""API クライアント抽象基底クラス・共通データクラス"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from src.utils.config_loader import ModelConfig, SettingsConfig


# ---------------------------------------------------------------------------
# 共通データクラス
# ---------------------------------------------------------------------------


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class CompletionRequest:
    messages: List[ChatMessage]
    model_name: str
    temperature: float
    max_tokens: int = 2048
    request_id: str = ""


@dataclass
class CompletionResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    raw_response: dict
    model_name: str


# ---------------------------------------------------------------------------
# エラー分類
# ---------------------------------------------------------------------------


class APIErrorType(Enum):
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    SERVER_ERROR = "server_error"
    AUTH_ERROR = "auth_error"
    INVALID_REQUEST = "invalid_request"


@dataclass
class APIError(Exception):
    error_type: APIErrorType
    message: str
    status_code: Optional[int]
    retryable: bool

    def __str__(self) -> str:
        return f"APIError({self.error_type.value}): {self.message} (status={self.status_code})"


# ---------------------------------------------------------------------------
# 抽象基底クラス
# ---------------------------------------------------------------------------


class BaseClient(ABC):
    def __init__(self, model_config: ModelConfig, settings: SettingsConfig):
        self.model_config = model_config
        self.settings = settings

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        """単一のチャット補完リクエストを実行する。"""
        pass

    @abstractmethod
    async def complete_batch(
        self, requests: List[CompletionRequest]
    ) -> List[CompletionResponse]:
        """バッチAPIを使って複数リクエストを一括送信する。"""
        pass

    def _classify_error(
        self, e: Exception, status_code: Optional[int] = None
    ) -> APIError:
        """プロバイダー固有の例外を共通の APIError に変換する。"""
        return APIError(
            error_type=APIErrorType.SERVER_ERROR,
            message=str(e),
            status_code=status_code,
            retryable=True,
        )
