import logging
from rag_eval.llm.base import BaseLLMClient, LLMResponse

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "claude-sonnet-4-20250514"


class AnthropicClient(BaseLLMClient):
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None) -> None:
        self._model   = model
        self._api_key = api_key
        logger.info("AnthropicClient ready — model: %s", model)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1000,
    ) -> LLMResponse:
        try:
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import SystemMessage, HumanMessage
        except ImportError as e:
            raise ImportError("Run: uv add langchain-anthropic") from e

        llm = ChatAnthropic(
            model_name=self._model,
            api_key=self._api_key,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=30,
            stop=None,
        )
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        content = (
            " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in response.content)
            if isinstance(response.content, list)
            else response.content
        )
        usage = response.response_metadata.get("usage", {})
        return LLMResponse(
            content=content,
            model=self._model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )

    def provider_name(self) -> str: return "anthropic"
    def model_name(self)    -> str: return self._model