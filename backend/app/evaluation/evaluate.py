"""RAG evaluation & configuration ablation harness for the FinBase knowledge base.

Usage:
    python -m app.evaluation.evaluate                     # Retrieval + ablations (no LLM key needed)
    python -m app.evaluation.evaluate --with-llm          # Full end-to-end eval via Gemini
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.chunking.chunker import chunk_document
from app.core.config import Settings, get_settings
from app.core.logging_config import setup_logging
from app.embeddings.embedder import EmbeddingService
from app.generation.llm_service import GroundedLLMService, build_citations_from_chunks
from app.ingestion.pdf_loader import load_all_pdfs
from app.preprocessing.cleaner import preprocess_document
from app.retrieval.hybrid_retriever import HybridRetriever
from app.utils.text_utils import tokenize_for_bm25
from app.vectorstore.chroma_store import ChromaVectorStore, StoredChunk, build_ephemeral_collection
from rank_bm25 import BM25Okapi

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
RESULTS_PATH = EVAL_DIR / "results.json"
RESULTS_CSV_PATH = EVAL_DIR / "retrieval_details.csv"


@dataclass
class EvalConfig:
    name: str
    chunk_size: int
    chunk_overlap: int
    deduplicate: bool
    top_k: int
    use_hybrid: bool
    min_similarity: float


def _is_chunk_relevant(chunk_meta: Dict[str, object], expected_sources: List[str], expected_sections: List[str]) -> bool:
    src = str(chunk_meta.get("source_document", ""))
    sec = str(chunk_meta.get("section", ""))
    if src not in expected_sources:
        return False
    if not expected_sections:
        return True
    for target in expected_sections:
        target_norm = target.lower().strip()
        if sec.lower().startswith(target_norm + ":") or sec.lower().startswith(target_norm + " ") or sec.lower() == target_norm:
            return True
    return False


def _score_retrieval_metrics(
    hits: List[StoredChunk],
    expected_sources: List[str],
    expected_sections: List[str],
) -> Tuple[float, float, float, float]:
    """Return (precision@k, recall@k_by_source_section, mrr, doc_hit)."""
    if not hits:
        return 0.0, 0.0, 0.0, 0.0

    relevant_flags = [
        _is_chunk_relevant(h.metadata, expected_sources, expected_sections) for h in hits
    ]
    precision = sum(relevant_flags) / len(hits)

    # Recall counts distinct expected (source) coverage for cross-doc questions, or section hit.
    matched_targets = set()
    if len(expected_sources) > 1:
        for h in hits:
            src = str(h.metadata.get("source_document", ""))
            if src in expected_sources:
                matched_targets.add(src)
        recall = len(matched_targets) / len(expected_sources)
    else:
        for h in hits:
            for exp_sec in expected_sections:
                if _is_chunk_relevant(h.metadata, expected_sources, [exp_sec]):
                    matched_targets.add(exp_sec)
        recall = len(matched_targets) / max(len(expected_sections), 1)

    mrr = 0.0
    for rank, is_rel in enumerate(relevant_flags, start=1):
        if is_rel:
            mrr = 1.0 / rank
            break

    hit_sources = {str(h.metadata.get("source_document", "")) for h in hits}
    doc_hit = len(hit_sources.intersection(expected_sources)) / max(len(expected_sources), 1)
    return precision, recall, mrr, doc_hit


def _run_ephemeral_retrieval(
    config: EvalConfig,
    cleaned_docs: list,
    embedder: EmbeddingService,
    questions: List[dict],
) -> Dict[str, object]:
    chunks = []
    for doc in cleaned_docs:
        chunks.extend(
            chunk_document(
                doc,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                deduplicate=config.deduplicate,
            )
        )

    _, collection = build_ephemeral_collection(
        chunks,
        embedder,
        collection_name=f"eval_{config.name.replace(' ', '_').replace('+', '_')[:40]}",
    )

    bm25_corpus = [tokenize_for_bm25(c.text) for c in chunks]
    bm25 = BM25Okapi(bm25_corpus) if chunks else None

    precisions, recalls, mrrs, doc_hits = [], [], [], []
    answerable_sims, unanswerable_sims = [], []
    per_question = []
    unanswerable_blocked = 0
    unanswerable_total = 0

    for item in questions:
        query = item["question"]
        q_vec = embedder.embed_query(query)
        cand_k = min(max(config.top_k * 10, 60), len(chunks))

        res = collection.query(
            query_embeddings=[q_vec],
            n_results=cand_k,
            include=["documents", "metadatas", "distances"],
        )
        dense_hits: List[StoredChunk] = []
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            dense_hits.append(StoredChunk(chunk_id=cid, text=text, metadata=meta, dense_score=sim))

        best_sim = dense_hits[0].dense_score if dense_hits else 0.0

        if not config.use_hybrid or bm25 is None:
            top_hits = dense_hits[: config.top_k]
        else:
            fused: Dict[str, StoredChunk] = {}
            for rank, h in enumerate(dense_hits, start=1):
                entry = fused.setdefault(h.chunk_id, h)
                entry.rrf_score += 1.0 / (60 + rank)
            q_tokens = tokenize_for_bm25(query)
            scores = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(chunks))
            top_bm25 = np.argsort(-scores)[:cand_k]
            for rank, idx in enumerate(top_bm25, start=1):
                if scores[idx] <= 0:
                    break
                c = chunks[int(idx)]
                entry = fused.setdefault(
                    c.chunk_id,
                    StoredChunk(chunk_id=c.chunk_id, text=c.text, metadata=c.metadata),
                )
                entry.bm25_score = float(scores[idx])
                entry.rrf_score += 1.0 / (60 + rank)

            type_boost = {"policy": 1.08, "table": 1.08, "exclusion": 1.12, "faq": 0.96, "operational_template": 0.92, "annexure": 0.85}
            for entry in fused.values():
                entry.rrf_score *= type_boost.get(str(entry.metadata.get("chunk_type", "policy")), 1.0)
            top_hits = sorted(fused.values(), key=lambda x: x.rrf_score, reverse=True)[: config.top_k]

        if item["answerable"]:
            answerable_sims.append(best_sim)
            p, r, mrr, dh = _score_retrieval_metrics(
                top_hits, item["expected_sources"], item["expected_sections"]
            )
            precisions.append(p)
            recalls.append(r)
            mrrs.append(mrr)
            doc_hits.append(dh)
            per_question.append({
                "id": item["id"],
                "type": item["question_type"],
                "category": item["category"],
                "best_sim": round(best_sim, 3),
                "precision_at_k": round(p, 3),
                "recall_at_k": round(r, 3),
                "mrr": round(mrr, 3),
                "doc_hit": round(dh, 3),
                "retrieved_sources": [
                    f"{h.metadata.get('source_document')} ({h.metadata.get('section_num')})"
                    for h in top_hits
                ],
            })
        else:
            unanswerable_total += 1
            unanswerable_sims.append(best_sim)
            blocked = best_sim < config.min_similarity
            if blocked:
                unanswerable_blocked += 1
            per_question.append({
                "id": item["id"],
                "type": item["question_type"],
                "category": item["category"],
                "best_sim": round(best_sim, 3),
                "blocked_by_threshold": blocked,
                "retrieved_sources": [
                    f"{h.metadata.get('source_document')} ({h.metadata.get('section_num')})"
                    for h in top_hits
                ],
            })

    return {
        "config": config.name,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "deduplicate": config.deduplicate,
        "top_k": config.top_k,
        "hybrid": config.use_hybrid,
        "total_chunks": len(chunks),
        "precision_at_k": round(float(np.mean(precisions)), 3),
        "recall_at_k": round(float(np.mean(recalls)), 3),
        "mrr": round(float(np.mean(mrrs)), 3),
        "doc_hit_rate": round(float(np.mean(doc_hits)), 3),
        "avg_answerable_sim": round(float(np.mean(answerable_sims)), 3),
        "avg_unanswerable_sim": round(float(np.mean(unanswerable_sims)), 3) if unanswerable_sims else None,
        "threshold_abstention_rate": f"{unanswerable_blocked}/{unanswerable_total}",
        "per_question": per_question,
    }


def _evaluate_end_to_end_llm(
    settings: Settings,
    questions: List[dict],
) -> Dict[str, object]:
    """Run live end-to-end generation against the persisted ChromaDB store and Gemini."""
    if not settings.is_llm_configured:
        return {"status": "pending", "reason": "GEMINI_API_KEY is not configured in backend/.env."}

    embedder = EmbeddingService(settings.embedding_model)
    store = ChromaVectorStore(settings, embedder)
    if store.count() == 0:
        store.index_directory(settings.resolved_data_dir)
    retriever = HybridRetriever(settings, store)
    llm = GroundedLLMService(settings)

    rows = []
    answer_keyword_scores = []
    numeric_scores = []
    citation_hits = []
    abstention_ok = 0
    abstention_total = 0

    for item in questions:
        t0 = time.perf_counter()
        ret = retriever.retrieve(item["question"])
        if not ret.passed_threshold or not ret.chunks:
            outcome_abstained = True
            answer = "[THRESHOLD_ABSTAIN]"
            citations = []
        else:
            out = llm.generate_grounded_answer(item["question"], item["question"], ret.chunks)
            outcome_abstained = out.abstained
            answer = out.answer
            citations = [] if out.abstained else build_citations_from_chunks(ret.chunks)
        latency = round((time.perf_counter() - t0) * 1000, 1)

        if item["answerable"]:
            ans_lower = answer.lower()
            kw_hits = [kw for kw in item["must_contain_keywords"] if kw.lower() in ans_lower]
            kw_score = len(kw_hits) / max(len(item["must_contain_keywords"]), 1)
            val_hits = [v for v in item["expected_values"] if v.replace("₹", "").lower() in ans_lower.replace("₹", "")]
            val_score = len(val_hits) / len(item["expected_values"]) if item["expected_values"] else 1.0
            cited_docs = {c.document for c in citations}
            cite_ok = 1.0 if all(s in cited_docs for s in item["expected_sources"]) else (
                len(cited_docs.intersection(item["expected_sources"])) / max(len(item["expected_sources"]), 1)
            )
            answer_keyword_scores.append(kw_score)
            numeric_scores.append(val_score)
            citation_hits.append(cite_ok)
            rows.append({
                "id": item["id"],
                "answerable": True,
                "abstained": outcome_abstained,
                "keyword_recall": round(kw_score, 3),
                "numeric_recall": round(val_score, 3),
                "citation_accuracy": round(cite_ok, 3),
                "latency_ms": latency,
                "answer_preview": answer[:240],
                "cited_documents": sorted(cited_docs),
            })
        else:
            abstention_total += 1
            if outcome_abstained:
                abstention_ok += 1
            rows.append({
                "id": item["id"],
                "answerable": False,
                "abstained": outcome_abstained,
                "latency_ms": latency,
                "answer_preview": answer[:240],
            })

    return {
        "status": "completed",
        "model": settings.gemini_model,
        "answer_keyword_recall": round(float(np.mean(answer_keyword_scores)), 3),
        "numeric_value_recall": round(float(np.mean(numeric_scores)), 3),
        "citation_accuracy": round(float(np.mean(citation_hits)), 3),
        "unsupported_question_abstention": f"{abstention_ok}/{abstention_total}",
        "per_question": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FinBase RAG pipeline.")
    parser.add_argument("--with-llm", action="store_true", help="Run live Gemini generation eval.")
    parser.add_argument(
        "--llm-only",
        action="store_true",
        help="Skip retrieval ablations (reuse existing results.json summary) and run only live Gemini eval.",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING")

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    if args.llm_only and RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        summary_rows = existing.get("ablation_summary", [])
        primary_per_question = existing.get("primary_per_question", [])
    else:
        raw_docs = load_all_pdfs(settings.resolved_data_dir)
        cleaned_docs = [preprocess_document(d) for d in raw_docs]
        embedder = EmbeddingService(settings.embedding_model)

        experiments = [
            EvalConfig("naive_no_dedup_700_dense_k4", 700, 100, False, 4, False, settings.min_cosine_similarity),
            EvalConfig("dedup_700_dense_k4", 700, 100, True, 4, False, settings.min_cosine_similarity),
            EvalConfig("dedup_900_120_dense_k5", 900, 120, True, 5, False, settings.min_cosine_similarity),
            EvalConfig("dedup_900_120_hybrid_k3", 900, 120, True, 3, True, settings.min_cosine_similarity),
            EvalConfig("dedup_900_120_hybrid_k5", 900, 120, True, 5, True, settings.min_cosine_similarity),
            EvalConfig("dedup_1200_150_hybrid_k5", 1200, 150, True, 5, True, settings.min_cosine_similarity),
        ]

        ablation_results = []
        for cfg in experiments:
            print(f"Running experiment: {cfg.name} ...")
            res = _run_ephemeral_retrieval(cfg, cleaned_docs, embedder, questions)
            ablation_results.append(res)

        summary_rows = [
            {k: v for k, v in r.items() if k != "per_question"} for r in ablation_results
        ]
        df = pd.DataFrame(summary_rows)
        print("\n=== Retrieval Ablation Results (Real Measured Metrics) ===")
        print(df.to_string(index=False))

        primary = next(r for r in ablation_results if r["config"] == "dedup_900_120_hybrid_k5")
        primary_per_question = primary["per_question"]
        pd.DataFrame(primary_per_question).to_csv(RESULTS_CSV_PATH, index=False)

    llm_eval: Dict[str, object] = (
        _evaluate_end_to_end_llm(settings, questions)
        if (args.with_llm or args.llm_only)
        else {"status": "pending", "reason": "Run with --with-llm after setting GEMINI_API_KEY in backend/.env."}
    )

    payload = {
        "embedding_model": settings.embedding_model,
        "dataset_questions": len(questions),
        "answerable_questions": sum(1 for q in questions if q["answerable"]),
        "unanswerable_questions": sum(1 for q in questions if not q["answerable"]),
        "min_cosine_similarity": settings.min_cosine_similarity,
        "ablation_summary": summary_rows,
        "primary_config": "dedup_900_120_hybrid_k5",
        "primary_per_question": primary_per_question,
        "llm_evaluation": llm_eval,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report to {RESULTS_PATH}")
    print(f"Saved per-question retrieval details to {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()
