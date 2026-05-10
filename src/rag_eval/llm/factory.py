import logging
from enum import Enum
from rag_eval.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    OPENAI    = "openai"
    ANTHROPIC = "anthropic"


class LLMFactory:

    @staticmethod
    def create(
        provider: LLMProvider | str = LLMProvider.OPENAI,
        model: str | None = None,
        api_key: str | None = None,
    ) -> BaseLLMClient:
        resolved = LLMProvider(provider)
        logger.info("Creating LLM — provider=%s model=%s", resolved.value, model or "default")

        match resolved:
            case LLMProvider.OPENAI:
                from rag_eval.llm.openai_client import OpenAIClient, DEFAULT_MODEL
                return OpenAIClient(model=model or DEFAULT_MODEL, api_key=api_key)
            case LLMProvider.ANTHROPIC:
                from rag_eval.llm.anthropic_client import AnthropicClient, DEFAULT_MODEL
                return AnthropicClient(model=model or DEFAULT_MODEL, api_key=api_key)
            case _:
                raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def from_config() -> BaseLLMClient:
        from rag_eval.config import get_settings
        cfg = get_settings()
        api_key = cfg.openai_api_key if cfg.llm_provider == "openai" else cfg.anthropic_api_key
        return LLMFactory.create(
            provider=cfg.llm_provider,
            model=cfg.llm_model,
            api_key=api_key,
        )