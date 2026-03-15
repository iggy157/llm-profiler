"""APIクライアント ファクトリ"""

from src.api.anthropic_client import AnthropicClient
from src.api.base import (
    APIError,
    APIErrorType,
    BaseClient,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
)
from src.api.gemini_client import GeminiClient
from src.api.openai_client import OpenAIClient
from src.utils.config_loader import ModelConfig, SettingsConfig


def create_client(model_config: ModelConfig, settings: SettingsConfig) -> BaseClient:
    """
    model_config.provider に応じて適切なクライアントを返す。

    Raises:
        ValueError: provider が未知の場合
        EnvironmentError: APIキーが環境変数に存在しない場合
    """
    if model_config.provider == "openai":
        return OpenAIClient(model_config, settings)
    elif model_config.provider == "anthropic":
        return AnthropicClient(model_config, settings)
    elif model_config.provider == "gemini":
        return GeminiClient(model_config, settings)
    else:
        raise ValueError(f"Unknown provider: {model_config.provider}")


__all__ = [
    "create_client",
    "BaseClient",
    "ChatMessage",
    "CompletionRequest",
    "CompletionResponse",
    "APIError",
    "APIErrorType",
    "OpenAIClient",
    "AnthropicClient",
    "GeminiClient",
]
