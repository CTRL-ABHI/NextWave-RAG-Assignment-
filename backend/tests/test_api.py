from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.api.dependencies import AppServices
from app.core.config import Settings
from app.core.constants import ABSTENTION_MESSAGE
from app.generation.llm_service import GenerationOutcome, LLMServiceError
from app.generation.memory import ConversationMemory
from app.main import create_app
from app.retrieval.hybrid_retriever import RetrievalResult
from app.vectorstore.chroma_store import StoredChunk


def _sample_chunk() -> StoredChunk:
    return StoredChunk(
        chunk_id="sample_5_c006",
        text="[Personal Loans | sample_5.pdf | Section 6.2: Foreclosure Charges & Rules]\nForeclosure charge is 3% prior to 24 months and 1.5% after 24 months.",
        metadata={
            "source_document": "sample_5.pdf",
            "document_title": "FinBase Personal Loans Master Policy & Operational Manual",
            "document_code": "FB-POL-PL-2026-V4",
            "document_category": "personal_loans",
            "category_label": "Personal Loans",
            "section": "Section 6.2: Foreclosure Charges & Rules",
            "page_number": 3,
            "policy_code": "FB-POL-PL-2026-V4",
            "effective_date": "October 1, 2026",
            "duplicate_count": 1,
        },
        dense_score=0.81,
        retrieval_method="hybrid",
    )


def _make_test_client(retrieval_result: RetrievalResult, llm_outcome=None, llm_side_effect=None) -> TestClient:
    settings = Settings(GEMINI_API_KEY="test-key-for-unit-test", AUTO_INDEX_ON_STARTUP=False)

    mock_store = MagicMock()
    mock_store.count.return_value = 120
    mock_store.get_indexed_documents.return_value = [
        {
            "source_document": "sample_5.pdf",
            "document_title": "FinBase Personal Loans Master Policy",
            "document_code": "FB-POL-PL-2026-V4",
            "document_category": "personal_loans",
            "effective_date": "October 1, 2026",
            "page_count": 26,
            "chunk_count": 20,
            "content_hash": "abcdef1234567890",
            "data_quality_notes": [],
        }
    ]

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = retrieval_result

    mock_llm = MagicMock()
    if llm_side_effect is not None:
        mock_llm.generate_grounded_answer.side_effect = llm_side_effect
    else:
        mock_llm.generate_grounded_answer.return_value = llm_outcome or GenerationOutcome(
            answer="The foreclosure charge is 3% of the outstanding principal before 24 months.",
            abstained=False,
            grounded=True,
            model="gemini-helium",
        )

    services = AppServices(
        settings=settings,
        embedder=MagicMock(),
        vector_store=mock_store,
        retriever=mock_retriever,
        llm_service=mock_llm,
        memory=ConversationMemory(),
    )
    app = create_app(settings=settings, services=services)
    return TestClient(app)


def test_health_and_sources_endpoints():
    ret = RetrievalResult("q", [_sample_chunk()], 0.81, True, None, ["personal_loans"])
    with _make_test_client(ret) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["indexed_chunks"] == 120

        s = client.get("/api/sources")
        assert s.status_code == 200
        assert s.json()["total_documents"] == 1
        assert s.json()["documents"][0]["source_document"] == "sample_5.pdf"


def test_chat_rejects_empty_question():
    ret = RetrievalResult("q", [_sample_chunk()], 0.81, True, None, ["personal_loans"])
    with _make_test_client(ret) as client:
        res = client.post("/api/chat", json={"question": "   "})
        assert res.status_code == 422


def test_chat_returns_grounded_answer_and_verified_citations():
    ret = RetrievalResult("q", [_sample_chunk()], 0.81, True, None, ["personal_loans"])
    with _make_test_client(ret) as client:
        res = client.post("/api/chat", json={"question": "What is the loan foreclosure fee?"})
        assert res.status_code == 200
        data = res.json()
        assert data["grounded"] is True
        assert data["abstained"] is False
        assert data["sources"][0]["document"] == "sample_5.pdf"
        assert data["sources"][0]["section"] == "Section 6.2: Foreclosure Charges & Rules"
        assert data["sources"][0]["page"] == 3
        assert data["conversation_id"]


def test_chat_abstains_safely_when_below_threshold():
    ret = RetrievalResult("home loan", [], 0.19, False, None, [])
    with _make_test_client(ret) as client:
        res = client.post("/api/chat", json={"question": "Does FinBase offer a 30-year home loan?"})
        assert res.status_code == 200
        data = res.json()
        assert data["abstained"] is True
        assert data["grounded"] is False
        assert data["sources"] == []
        assert data["answer"] == ABSTENTION_MESSAGE


def test_chat_handles_llm_failure_without_leaking_secrets():
    ret = RetrievalResult("q", [_sample_chunk()], 0.81, True, None, ["personal_loans"])
    with _make_test_client(
        ret, llm_side_effect=LLMServiceError("The language model service returned an error.")
    ) as client:
        res = client.post("/api/chat", json={"question": "What is the foreclosure charge?"})
        assert res.status_code == 502
        assert "test-key-for-unit-test" not in res.text


def test_chat_follow_up_and_reset():
    ret = RetrievalResult("q", [_sample_chunk()], 0.81, True, None, ["personal_loans"])
    with _make_test_client(ret) as client:
        first = client.post(
            "/api/chat",
            json={"question": "What is the foreclosure fee for personal loans?", "conversation_id": "conv-1"},
        )
        assert first.status_code == 200
        second = client.post(
            "/api/chat",
            json={"question": "What about after 24 months?", "conversation_id": "conv-1"},
        )
        assert second.status_code == 200
        assert "foreclosure fee" in second.json()["standalone_query"].lower()

        cleared = client.delete("/api/conversations/conv-1")
        assert cleared.status_code == 200
        assert cleared.json()["cleared"] is True
