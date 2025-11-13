import os
from dataclasses import dataclass
from typing import Optional


def _get_env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if value:
        return value
    raise ValueError(f"Missing required environment variable: {name}")


@dataclass
class AppConfig:
    database_url: str
    collection_name: str
    pdf_path: Optional[str]
    google_api_key: Optional[str]
    google_model: str
    google_embedding_model: str
    openai_api_key: Optional[str]
    openai_model: str
    openai_embedding_model: str
    embedding_provider: Optional[str]
    llm_provider: Optional[str]
    chunk_size: int
    chunk_overlap: int
    retriever_top_k: int


def load_config(require_database: bool = True) -> AppConfig:
    return AppConfig(
        database_url=_require_env("DATABASE_URL") if require_database else os.getenv("DATABASE_URL", ""),
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME", "documents"),
        pdf_path=os.getenv("PDF_PATH"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        google_model=os.getenv("GOOGLE_LLM_MODEL", "models/gemini-1.5-flash"),
        google_embedding_model=os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER"),
        llm_provider=os.getenv("LLM_PROVIDER"),
        chunk_size=_get_env_int("CHUNK_SIZE", 1200),
        chunk_overlap=_get_env_int("CHUNK_OVERLAP", 150),
        retriever_top_k=_get_env_int("RETRIEVER_TOP_K", 4),
    )
