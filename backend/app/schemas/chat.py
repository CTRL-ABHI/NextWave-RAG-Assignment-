from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Incoming request body for POST /api/chat."""

    question: str = Field(..., min_length=1, max_length=2000, description="Customer financial question.")
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional session ID for follow-up question resolution.",
    )
    category_filter: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional knowledge-base category filter.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional override for number of retrieved chunks.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_reject_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        return cleaned

    @field_validator("conversation_id", "category_filter")
    @classmethod
    def normalize_optional_str(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class SourceCitation(BaseModel):
    """Citation constructed strictly from retrieved chunk metadata."""

    document: str
    document_title: str
    document_code: str = ""
    category: str
    section: str
    page: int
    policy_code: Optional[str] = None
    effective_date: str = ""
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    retrieval_method: str = "hybrid"
    excerpt: str = ""
    duplicate_count: int = 1


class ChatResponse(BaseModel):
    """Structured response returned by POST /api/chat."""

    answer: str
    conversation_id: str
    standalone_query: str
    sources: List[SourceCitation] = Field(default_factory=list)
    grounded: bool
    abstained: bool = False
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = 0.0
    model: Optional[str] = None


class SourceDocumentInfo(BaseModel):
    """Metadata summary for an indexed knowledge-base PDF."""

    source_document: str
    document_title: str
    document_code: str
    document_category: str
    effective_date: str
    page_count: int
    chunk_count: int
    content_hash: str
    data_quality_notes: List[str] = Field(default_factory=list)


class SourcesResponse(BaseModel):
    total_documents: int
    total_chunks: int
    embedding_model: str
    documents: List[SourceDocumentInfo]


class HealthResponse(BaseModel):
    status: str
    indexed_documents: int
    indexed_chunks: int
    embedding_model: str
    llm_configured: bool
    llm_model: str
    hybrid_search_enabled: bool
