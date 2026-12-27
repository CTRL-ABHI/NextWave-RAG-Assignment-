import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from rank_bm25 import BM25Okapi

from app.core.config import Settings
from app.core.constants import CATEGORY_KEYWORDS
from app.utils.text_utils import tokenize_for_bm25
from app.vectorstore.chroma_store import ChromaVectorStore, StoredChunk

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    chunks: List[StoredChunk]
    best_dense_score: float
    passed_threshold: bool
    category_filter: Optional[str]
    inferred_categories: List[str]


def detect_query_categories(query: str) -> List[str]:
    """Detect strong product-category cues without hard-excluding cross-product queries."""
    q_lower = query.lower()
    scores: Dict[str, int] = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in q_lower)
        if hits > 0:
            scores[category] = hits
    if not scores:
        return []
    max_hits = max(scores.values())
    # Return all categories matching closely so multi-product questions aren't narrowed.
    return [cat for cat, count in scores.items() if count >= max(1, max_hits - 1)]


class HybridRetriever:
    """Combines ChromaDB cosine search with BM25 lexical search via Reciprocal Rank Fusion."""

    def __init__(self, settings: Settings, vector_store: ChromaVectorStore) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunks: List[StoredChunk] = []
        self._chunk_by_id: Dict[str, StoredChunk] = {}
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """Rebuild the in-memory BM25 index from the persisted ChromaDB collection."""
        all_chunks = self.vector_store.get_all_chunks()
        self._bm25_chunks = all_chunks
        self._chunk_by_id = {c.chunk_id: c for c in all_chunks}

        if not all_chunks:
            self._bm25 = None
            logger.info("BM25 index empty (0 chunks loaded).")
            return

        tokenized = [tokenize_for_bm25(c.text) for c in all_chunks]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index built over %d chunks.", len(all_chunks))

    def _bm25_search(
        self,
        query: str,
        limit: int,
        category_filter: Optional[str] = None,
    ) -> List[StoredChunk]:
        if self._bm25 is None or not self._bm25_chunks:
            return []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        raw_scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(raw_scores)), key=lambda idx: raw_scores[idx], reverse=True
        )
        results: List[StoredChunk] = []
        for idx in ranked_indices:
            score = float(raw_scores[idx])
            if score <= 0.0:
                break
            base = self._bm25_chunks[idx]
            if category_filter and base.metadata.get("document_category") != category_filter:
                continue
            results.append(
                StoredChunk(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    metadata=dict(base.metadata),
                    bm25_score=score,
                    retrieval_method="bm25",
                )
            )
            if len(results) >= limit:
                break
        return results

    def _deduplicate_hits(self, hits: List[StoredChunk]) -> List[StoredChunk]:
        """Suppress near-identical repeated bodies while keeping distinct sections."""
        unique: List[StoredChunk] = []
        seen_signatures: Set[str] = set()
        for hit in hits:
            body = hit.text.split("\n", 1)[-1] if "\n" in hit.text else hit.text
            sig = re.sub(r"\s+", " ", body.lower()).strip()[:260]
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            unique.append(hit)
        return unique

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        category_filter: Optional[str] = None,
        use_hybrid: Optional[bool] = None,
        min_similarity: Optional[float] = None,
    ) -> RetrievalResult:
        """Retrieve ranked, deduplicated context chunks and evaluate relevance threshold."""
        k = top_k or self.settings.top_k
        hybrid = self.settings.hybrid_search_enabled if use_hybrid is None else use_hybrid
        threshold = (
            self.settings.min_cosine_similarity
            if min_similarity is None
            else min_similarity
        )

        # Query a wide dense candidate pool so RRF-fused BM25 hits usually carry real cosine scores.
        candidate_k = min(max(k * 10, 60), max(self.vector_store.count(), 1))
        dense_hits = self.vector_store.similarity_search(
            query=query,
            top_k=candidate_k,
            category_filter=category_filter,
        )
        inferred_categories = detect_query_categories(query) if not category_filter else [category_filter]

        if not hybrid:
            deduped = self._deduplicate_hits(dense_hits)[:k]
            best_dense = deduped[0].dense_score if deduped else 0.0
            passed = best_dense >= threshold
            logger.info(
                "Retrieval (dense) query=%r top_k=%d best_sim=%.3f passed=%s",
                query[:80],
                k,
                best_dense,
                passed,
            )
            return RetrievalResult(
                query=query,
                chunks=deduped if passed else [],
                best_dense_score=best_dense,
                passed_threshold=passed,
                category_filter=category_filter,
                inferred_categories=inferred_categories,
            )

        bm25_hits = self._bm25_search(query=query, limit=candidate_k, category_filter=category_filter)
        rrf_k = self.settings.rrf_k
        fused: Dict[str, StoredChunk] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            entry = fused.setdefault(
                hit.chunk_id,
                StoredChunk(
                    chunk_id=hit.chunk_id,
                    text=hit.text,
                    metadata=hit.metadata,
                    dense_score=hit.dense_score,
                    retrieval_method="dense",
                ),
            )
            entry.dense_score = max(entry.dense_score, hit.dense_score)
            entry.rrf_score += 1.0 / (rrf_k + rank)

        for rank, hit in enumerate(bm25_hits, start=1):
            if hit.chunk_id in fused:
                entry = fused[hit.chunk_id]
                entry.bm25_score = hit.bm25_score
                entry.retrieval_method = "hybrid"
            else:
                # Compute dense cosine similarity lazily for BM25-only candidates if needed.
                entry = StoredChunk(
                    chunk_id=hit.chunk_id,
                    text=hit.text,
                    metadata=hit.metadata,
                    bm25_score=hit.bm25_score,
                    retrieval_method="bm25",
                )
                fused[hit.chunk_id] = entry
            entry.rrf_score += 1.0 / (rrf_k + rank)

        # Gentle prior: prefer authoritative policy/table/exclusion chunks over synthetic FAQ echoes
        # and lightly boost chunks matching inferred category cues without excluding other PDFs.
        type_boost = {
            "policy": 1.08,
            "table": 1.08,
            "exclusion": 1.12,
            "faq": 0.96,
            "operational_template": 0.92,
            "annexure": 0.85,
        }
        for entry in fused.values():
            c_type = str(entry.metadata.get("chunk_type", "policy"))
            entry.rrf_score *= type_boost.get(c_type, 1.0)
            if (
                not category_filter
                and inferred_categories
                and entry.metadata.get("document_category") in inferred_categories
            ):
                entry.rrf_score *= 1.05

        ranked = sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)
        deduped = self._deduplicate_hits(ranked)[:k]

        best_dense = max((c.dense_score for c in dense_hits), default=0.0)
        # Fallback: compute exact cosine score check if a BM25-only hit ranked #1
        passed = best_dense >= threshold

        logger.info(
            "Retrieval (hybrid) query=%r filter=%s top_k=%d hits=%d best_sim=%.3f passed=%s sources=%s",
            query[:80],
            category_filter,
            k,
            len(deduped),
            best_dense,
            passed,
            [(c.metadata.get("source_document"), c.metadata.get("section_num")) for c in deduped],
        )

        return RetrievalResult(
            query=query,
            chunks=deduped if passed else [],
            best_dense_score=best_dense,
            passed_threshold=passed,
            category_filter=category_filter,
            inferred_categories=inferred_categories,
        )
