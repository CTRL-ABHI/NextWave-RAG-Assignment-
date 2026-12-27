from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings (Google GenAI Interactions API)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_timeout_seconds: float = Field(default=60.0, alias="GEMINI_TIMEOUT_SECONDS")
    gemini_max_output_tokens: int = Field(default=1024, alias="GEMINI_MAX_OUTPUT_TOKENS")
    gemini_thinking_level: str = Field(default="minimal", alias="GEMINI_THINKING_LEVEL")

    # Embeddings & vector database
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    embedding_backend: str = Field(default="auto", alias="EMBEDDING_BACKEND")
    vector_db_path: str = Field(default="./vector_store", alias="VECTOR_DB_PATH")
    collection_name: str = Field(default="finbase_knowledge_base", alias="COLLECTION_NAME")
    data_dir: str = Field(default="../data", alias="DATA_DIR")

    # Chunking & indexing
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    deduplicate_chunks: bool = Field(default=True, alias="DEDUPLICATE_CHUNKS")

    # Retrieval
    top_k: int = Field(default=5, alias="TOP_K")
    hybrid_search_enabled: bool = Field(default=True, alias="HYBRID_SEARCH_ENABLED")
    rrf_k: int = Field(default=60, alias="RRF_K")
    min_cosine_similarity: float = Field(default=0.32, alias="MIN_COSINE_SIMILARITY")
    max_context_chars: int = Field(default=6000, alias="MAX_CONTEXT_CHARS")

    # Conversation memory
    max_history_turns: int = Field(default=6, alias="MAX_HISTORY_TURNS")
    session_ttl_seconds: int = Field(default=3600, alias="SESSION_TTL_SECONDS")

    # API & logging
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    auto_index_on_startup: bool = Field(default=True, alias="AUTO_INDEX_ON_STARTUP")

    @property
    def resolved_data_dir(self) -> Path:
        path = Path(self.data_dir)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def resolved_vector_db_path(self) -> Path:
        path = Path(self.vector_db_path)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:5173"]

    @property
    def is_llm_configured(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key) and not key.startswith("your_") and key != "changeme"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
