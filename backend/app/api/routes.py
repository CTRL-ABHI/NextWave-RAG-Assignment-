import json
import logging
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status

from app.api.dependencies import AppServices
from app.core.constants import ABSTENTION_MESSAGE
from app.generation.llm_service import LLMServiceError, build_citations_from_chunks
from app.generation.memory import build_standalone_query
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SourceDocumentInfo,
    SourcesResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()

EVAL_RESULTS_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "results.json"


def _get_services(request: Request) -> AppServices:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application services are not initialized yet.",
        )
    return services


@router.get("/", tags=["System"])
def root() -> dict:
    return {
        "service": "FinBase Customer Support Assistant API",
        "docs": "/docs",
        "health": "/health",
    }


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    services = _get_services(request)
    docs = services.vector_store.get_indexed_documents()
    return HealthResponse(
        status="ok",
        indexed_documents=len(docs),
        indexed_chunks=services.vector_store.count(),
        embedding_model=services.settings.embedding_model,
        llm_configured=services.settings.is_llm_configured,
        llm_model=services.settings.gemini_model,
        hybrid_search_enabled=services.settings.hybrid_search_enabled,
    )


@router.get("/api/sources", response_model=SourcesResponse, tags=["Knowledge Base"])
def list_sources(request: Request) -> SourcesResponse:
    services = _get_services(request)
    raw_docs = services.vector_store.get_indexed_documents()
    documents = [
        SourceDocumentInfo(
            source_document=d["source_document"],
            document_title=d["document_title"],
            document_code=d.get("document_code", ""),
            document_category=d["document_category"],
            effective_date=d.get("effective_date", ""),
            page_count=int(d.get("page_count", 0)),
            chunk_count=int(d.get("chunk_count", 0)),
            content_hash=str(d.get("content_hash", ""))[:12],
            data_quality_notes=list(d.get("data_quality_notes", [])),
        )
        for d in raw_docs
    ]
    return SourcesResponse(
        total_documents=len(documents),
        total_chunks=services.vector_store.count(),
        embedding_model=services.settings.embedding_model,
        documents=documents,
    )


@router.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    services = _get_services(request)
    start_time = time.perf_counter()

    if services.vector_store.count() == 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The knowledge base has not been indexed yet. Run scripts/ingest.py first.",
        )

    session_id = services.memory.ensure_session_id(payload.conversation_id)
    history = services.memory.get_history(session_id)
    standalone_query = build_standalone_query(payload.question, history)

    try:
        retrieval = services.retriever.retrieve(
            query=standalone_query,
            top_k=payload.top_k,
            category_filter=payload.category_filter,
        )
    except Exception as exc:
        logger.exception("Retrieval failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to search the knowledge base. Please try again.",
        ) from exc

    if not retrieval.passed_threshold or not retrieval.chunks:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        services.memory.add_exchange(
            conversation_id=session_id,
            user_question=payload.question,
            standalone_query=standalone_query,
            assistant_answer=ABSTENTION_MESSAGE,
        )
        logger.info(
            "Abstained (below threshold) session=%s best_sim=%.3f latency=%.1fms",
            session_id[:8],
            retrieval.best_dense_score,
            latency_ms,
        )
        return ChatResponse(
            answer=ABSTENTION_MESSAGE,
            conversation_id=session_id,
            standalone_query=standalone_query,
            sources=[],
            grounded=False,
            abstained=True,
            confidence_score=round(retrieval.best_dense_score, 3),
            latency_ms=latency_ms,
            model=None,
        )

    try:
        outcome = services.llm_service.generate_grounded_answer(
            question=payload.question,
            standalone_query=standalone_query,
            chunks=retrieval.chunks,
            history=history,
        )
    except LLMServiceError as exc:
        msg = str(exc)
        code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if "GEMINI_API_KEY" in msg
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=code, detail=msg) from exc

    citations = (
        []
        if outcome.abstained
        else build_citations_from_chunks(retrieval.chunks)
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

    services.memory.add_exchange(
        conversation_id=session_id,
        user_question=payload.question,
        standalone_query=standalone_query,
        assistant_answer=outcome.answer,
    )

    logger.info(
        "Answered session=%s grounded=%s abstained=%s sources=%d best_sim=%.3f latency=%.1fms",
        session_id[:8],
        outcome.grounded,
        outcome.abstained,
        len(citations),
        retrieval.best_dense_score,
        latency_ms,
    )

    return ChatResponse(
        answer=outcome.answer,
        conversation_id=session_id,
        standalone_query=standalone_query,
        sources=citations,
        grounded=outcome.grounded,
        abstained=outcome.abstained,
        confidence_score=round(retrieval.best_dense_score, 3),
        latency_ms=latency_ms,
        model=outcome.model,
    )


@router.delete("/api/conversations/{conversation_id}", tags=["Chat"])
def reset_conversation(conversation_id: str, request: Request) -> dict:
    services = _get_services(request)
    cleared = services.memory.clear_session(conversation_id)
    return {"conversation_id": conversation_id, "cleared": cleared}


@router.get("/api/evaluation", tags=["Evaluation"])
def get_evaluation_results() -> dict:
    """Return the latest real evaluation report if evaluation has been run."""
    if not EVAL_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation results have not been generated yet. Run backend/app/evaluation/evaluate.py.",
        )
    try:
        return json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.exception("Failed to read evaluation results: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to load evaluation results.",
        ) from exc
