import logging
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.embeddings.embedder import EmbeddingService
from app.generation.llm_service import GroundedLLMService
from app.generation.memory import ConversationMemory
from app.retrieval.hybrid_retriever import HybridRetriever
from app.vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    """Container for initialized singleton services attached to FastAPI app state."""

    settings: Settings
    embedder: EmbeddingService
    vector_store: ChromaVectorStore
    retriever: HybridRetriever
    llm_service: GroundedLLMService
    memory: ConversationMemory


def build_services(settings: Settings | None = None, auto_index: bool | None = None) -> AppServices:
    """Initialize RAG services once at startup (optionally running idempotent ingestion)."""
    cfg = settings or get_settings()
    should_index = cfg.auto_index_on_startup if auto_index is None else auto_index

    embedder = EmbeddingService(
        model_name=cfg.embedding_model,
        backend=cfg.embedding_backend,
    )
    vector_store = ChromaVectorStore(settings=cfg, embedder=embedder)

    if should_index:
        try:
            vector_store.index_directory(cfg.resolved_data_dir, force_reindex=False)
        except Exception as exc:
            logger.exception("Auto-indexing failed during startup: %s", exc)

    retriever = HybridRetriever(settings=cfg, vector_store=vector_store)
    llm_service = GroundedLLMService(settings=cfg)
    memory = ConversationMemory(
        max_turns=cfg.max_history_turns,
        ttl_seconds=cfg.session_ttl_seconds,
    )

    return AppServices(
        settings=cfg,
        embedder=embedder,
        vector_store=vector_store,
        retriever=retriever,
        llm_service=llm_service,
        memory=memory,
    )
