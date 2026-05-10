import os
import logging
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

# Set before any langchain_community import — suppresses USER_AGENT warning
os.environ.setdefault("USER_AGENT", "rag-eval-platform/0.1.0")

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM providers ─────────────────────────────────────────────────────────
    openai_api_key: str
    anthropic_api_key: str = ""

    llm_provider: str      = "openai"
    llm_model: str         = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int    = 1000

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_model: str = "text-embedding-3-small"

    # ── Vector store ──────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str  = "rag_eval_docs"

    # ── RAG pipeline ──────────────────────────────────────────────────────────
    chunk_size: int    = 1000
    chunk_overlap: int = 200
    retriever_k: int   = 4

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_judge_model: str = "gpt-4o-mini"

    # ── LangSmith ─────────────────────────────────────────────────────────────
    langsmith_api_key: str  = ""
    langsmith_project: str  = "rag-eval-platform"
    langsmith_tracing: bool = False

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings — constructed once per process.
    Sets env vars before LangChain imports happen.
    """
    settings = Settings()

    # Corporate network SSL fix
    import certifi
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
    os.environ["SSL_CERT_FILE"]      = certifi.where()

    # LangSmith tracing
    if settings.langsmith_tracing and settings.langsmith_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"]     = settings.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"]     = settings.langsmith_project
        logger.info("LangSmith tracing enabled — project: %s", settings.langsmith_project)
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    logger.info(
        "Config loaded — provider=%s model=%s embedding=%s",
        settings.llm_provider,
        settings.llm_model,
        settings.embedding_model,
    )
    return settings