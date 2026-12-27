from app.generation.llm_service import build_citations_from_chunks
from app.generation.memory import ConversationMemory, build_standalone_query, is_likely_follow_up
from app.retrieval.hybrid_retriever import detect_query_categories
from app.vectorstore.chroma_store import StoredChunk


def test_follow_up_detection_and_query_rewrite():
    memory = ConversationMemory(max_turns=4, ttl_seconds=60)
    sid = memory.ensure_session_id(None)
    assert not is_likely_follow_up("What is the minimum FD deposit amount?")
    assert is_likely_follow_up("What about senior citizens?")
    assert is_likely_follow_up("And after 24 months?")

    memory.add_exchange(
        sid,
        user_question="What is the interest rate for a 1-year fixed deposit?",
        standalone_query="What is the interest rate for a 1-year fixed deposit?",
        assistant_answer="The regular customer rate is 7.50% p.a.",
    )
    history = memory.get_history(sid)
    rewritten = build_standalone_query("What about senior citizens?", history)
    assert "What about senior citizens?" in rewritten
    assert "1-year fixed deposit" in rewritten

    assert memory.clear_session(sid) is True
    assert memory.get_history(sid) == []


def test_standalone_question_not_polluted_by_history():
    memory = ConversationMemory()
    sid = memory.ensure_session_id("s1")
    memory.add_exchange(sid, "What is the FD rate?", "What is the FD rate?", "7.50% p.a.")
    history = memory.get_history(sid)
    q = "What are the accepted Officially Valid Documents for Video KYC?"
    assert build_standalone_query(q, history) == q


def test_category_detection_supports_cross_document_queries():
    cats_single = detect_query_categories("What are the personal loan foreclosure charges?")
    assert "personal_loans" in cats_single

    cats_multi = detect_query_categories(
        "What is the UPI daily limit and when is 2FA mandatory?"
    )
    assert "payments_upi" in cats_multi
    assert "kyc_security" in cats_multi


def test_citation_builder_uses_only_chunk_metadata_and_deduplicates():
    chunks = [
        StoredChunk(
            chunk_id="c1",
            text="[Personal Loans | sample_5.pdf | Section 6.2: Foreclosure Charges & Rules]\nForeclosure charge is 3% before 24 months.",
            metadata={
                "source_document": "sample_5.pdf",
                "document_title": "FinBase Personal Loans Master Policy",
                "document_code": "FB-POL-PL-2026-V4",
                "category_label": "Personal Loans",
                "section": "Section 6.2: Foreclosure Charges & Rules",
                "page_number": 3,
                "policy_code": "FB-POL-PL-2026-V4",
                "effective_date": "October 1, 2026",
                "duplicate_count": 1,
            },
            dense_score=0.7846,
            retrieval_method="hybrid",
        ),
        StoredChunk(
            chunk_id="c2",
            text="Duplicate section/page excerpt.",
            metadata={
                "source_document": "sample_5.pdf",
                "document_title": "FinBase Personal Loans Master Policy",
                "category_label": "Personal Loans",
                "section": "Section 6.2: Foreclosure Charges & Rules",
                "page_number": 3,
            },
            dense_score=0.72,
            retrieval_method="dense",
        ),
    ]
    citations = build_citations_from_chunks(chunks)
    assert len(citations) == 1
    assert citations[0].document == "sample_5.pdf"
    assert citations[0].page == 3
    assert citations[0].relevance_score == 0.785
    assert citations[0].retrieval_method == "hybrid"
