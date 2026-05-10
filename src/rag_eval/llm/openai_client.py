import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from rag_eval.llm.base import BaseLLMClient, LLMResponse

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIClient(BaseLLMClient):
    """
    OpenAI via LangChain — auto-traces to LangSmith when
    LANGCHAIN_TRACING_V2=true is set in environment.
    """

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None) -> None:
        self._model = model
        self._llm   = ChatOpenAI(model=model, api_key=api_key)  # type: ignore[arg-type]
        logger.info("OpenAIClient ready — model: %s", model)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1000,
    ) -> LLMResponse:
        llm = self._llm.bind(temperature=temperature, max_tokens=max_tokens)
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        content = (
            " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in response.content)
            if isinstance(response.content, list)
            else response.content
        )

        usage = response.response_metadata.get("token_usage", {})
        return LLMResponse(
            content=content,
            model=response.response_metadata.get("model_name", self._model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    def provider_name(self) -> str: return "openai"
    def model_name(self)    -> str: return self._model