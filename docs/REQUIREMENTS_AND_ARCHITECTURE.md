# Requirements Analysis, Dataset Audit & Architecture Plan

## 1. Document Authority & Conflict Resolution

| Source | Role | Conflicts / Differences | Resolution |
| --- | --- | --- | --- |
| `AIML_Engineering_Assignment.docx` | **Authoritative official assessment** | Permits candidate-selected stack; specifies core RAG, citations, follow-ups, abstention, evaluation, bonus features, and 3 submission deliverables. | Followed as the primary contract for all scope and evaluation priorities. |
| `ARTH – Python Full Stack Developer Assignment Ref Material.pdf` | Implementation guidance | Suggests `google-generativeai` (deprecated legacy SDK) and LangChain wrappers (`langchain`, `langchain-community`, `langchain-text-splitters`). Also uses illustrative `backend/data/` layout and `POST /api/chat`. | Use current `google-genai` SDK (`>=3.8.0`) with Interactions API and `gemini-helium`. Skip LangChain dependency bloat in favor of clean, inspectable Python modules for PyMuPDF extraction, section/table-aware chunking, BM25 + dense RRF retrieval, and ChromaDB persistence. |

## 2. Evaluation Weightage (Authoritative)

| Evaluation Area | Weight | Design Emphasis |
| --- | --- | --- |
| RAG Quality & Answer Accuracy | **25%** | Exact INR/percentage preservation, missing-glyph repair (`■` → `₹`), table-to-structured-text conversion, multi-layer hallucination prevention. |
| Retrieval & Evaluation Strategy | **20%** | Section-aware chunking, duplicate/template handling, hybrid Dense + BM25 RRF retrieval, 28-question ground-truth eval across all 6 PDFs + unanswerables, configuration ablation experiments. |
| AI/ML Understanding | **15%** | Documented rationale for `all-MiniLM-L6-v2`, cosine similarity vs distance, canonical deduplication, RRF, relevance gating, query rewriting for follow-ups. |
| System Design & Architecture | **15%** | Clean layered FastAPI + React architecture, idempotent hash-tracked ingestion, persistent ChromaDB with startup rebuild fallback, session-scoped memory. |
| Code Quality | **10%** | Modular PEP 8 Python, Pydantic v2 schemas, structured logging, pytest suite, no hardcoded secrets or mock answers. |
| Documentation & Explanation | **10%** | Complete README, Mermaid architecture diagram, data-quality audit, measured evaluation results, deployment guide, 5-minute video script. |
| UI/UX & Usability | **5%** | Clean, responsive FinBase customer support interface with citations, relevance badges, category shortcuts, follow-ups, and clear abstention styling. |

## 3. Requirement-to-Implementation Checklist

- [x] Read both assignment documents and all 6 supplied PDFs completely
- [x] Ingest all 6 PDFs with PyMuPDF (page-by-page + table extraction)
- [x] Preserve headings, policy codes, currency symbols (`I`/`■` → `₹`, 689 repairs), percentages, dates, tables, and conditions
- [x] Detect empty/corrupt pages, repeated boilerplate, and document internal discrepancies
- [x] Hash-tracked idempotent re-indexing without duplicate ChromaDB records (0.986s skip when unchanged)
- [x] Section-aware, table-preserving chunking with rich metadata (`source_document`, `document_title`, `document_code`, `page_number`, `section`, `document_category`, `policy_code`, `effective_date`, `chunk_type`)
- [x] Canonical deduplication of repeated synthetic FAQ/template clauses (946 → 141 chunks) while retaining clause code lineage in metadata
- [x] Local embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`) with single-load caching and dimension checks
- [x] Persistent ChromaDB vector store with metadata filtering
- [x] Hybrid retrieval (ChromaDB cosine similarity + BM25 keyword search fused with Reciprocal Rank Fusion) with configurable Top-K and relevance threshold
- [x] Query rewriting for multi-turn follow-up questions (history used ONLY to disambiguate intent, never as a source of financial facts)
- [x] Grounded generation via `google-genai` Interactions API (`gemini-helium`), prompt-injection defense, numerical fidelity, and conflict handling *(live Gemini API verification pending user's `GEMINI_API_KEY`)*
- [x] Backend-constructed citations from actual retrieved chunk metadata (never LLM-invented)
- [x] Controlled insufficient-context abstention when retrieval confidence falls below threshold or context does not answer the question
- [x] FastAPI endpoints: `GET /health`, `POST /api/chat`, `GET /api/sources`, `DELETE /api/conversations/{conversation_id}`, `GET /api/evaluation`
- [x] Responsive React + Vite frontend with FinBase branding, category shortcuts, suggested questions, source cards, relevance badges, error handling, follow-ups, and reset *(built cleanly via `vite build`)*
- [x] 28-question evaluation dataset built from verified PDF facts across direct, numerical, conditional, comparison, multi-condition, paraphrased, cross-document, exclusion, and unanswerable categories
- [x] Real evaluation runner measuring Precision@K, Recall@K, MRR, Doc Hit Rate, and 6-config ablations *(live `--with-llm` run pending `GEMINI_API_KEY`)*
- [x] Pytest test suite (16/16 passing) covering extraction, preprocessing, chunking, citations, query rewriting, API validation, LLM failures, abstention, and follow-ups
- [x] Dockerfile, docker-compose, Render/Vercel deployment configs, clean `.gitignore`, `.env.example` files, README, and 5-minute video outline *(public URL deployment pending user's cloud credentials)*

## 4. Dataset Inventory & Critical Data-Quality Audit

All 6 supplied PDFs have **Effective Date: October 1, 2026** and total **152 pages**:

| File | Document Title | Doc Code | Pages | Category |
| --- | --- | --- | --- | --- |
| `sample_1.pdf` | FinBase Fixed Deposits & Wealth Products Master Guidelines | `FB-POL-FDW-2026-V3` | 25 | `fixed_deposits_wealth` |
| `sample_2.pdf` | FinBase Payments, UPI & Refund Settlement SOP | `FB-SOP-PAY-2026-V4` | 25 | `payments_upi` |
| `sample_3.pdf` | FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement | `FB-POL-CC-2026-V5` | 26 | `credit_cards` |
| `sample_4.pdf` | FinBase Digital Savings Accounts & Banking Operations Manual | `FB-POL-SAV-2026-V3` | 25 | `savings_banking` |
| `sample_5.pdf` | FinBase Personal Loans Master Policy & Operational Manual | `FB-POL-PL-2026-V4` | 26 | `personal_loans` |
| `sample_6.pdf` | FinBase KYC Verification, Compliance & Security Master Document | `FB-POL-KYC-SEC-2026-V5` | 25 | `kyc_security` |

### Verified Quirks & Discrepancies in the Source PDFs

1. **Missing INR glyph (`■` visually / ASCII `I` in PyMuPDF):** Visually confirmed on rendered pages (`sample_1.pdf` p.1, `sample_4.pdf` p.2, `sample_5.pdf` p.9) that the PDF font lacked the `₹` (U+20B9) glyph and rendered a solid square `■`. Inspecting PyMuPDF's raw extracted text revealed its ToUnicode CMap maps that glyph to ASCII `'I'` (`0x49`, producing `I1,000`, `I50,00,000`, `I999`, etc. — 686 occurrences across all 6 PDFs, 0 non-currency false positives). Preprocessing repairs both `I` (with `(?<![A-Za-z])`) and `■`/`\ufffd` before digits → `₹`.
2. **Literal Markdown syntax in PDF text:** Bold markers (`**...**`) and backticks (`` `...` ``) appear literally in extracted text; stripped carefully without removing values.
3. **Massive template repetition:**
   - Operational sections (`sample_1` §§6–20, `sample_2` §§4–20, `sample_3` §§4–20, `sample_4` §§4–20, `sample_5` §§7–20, `sample_6` §§7–20) repeat identical policy rules and tables with incremented section/rule codes.
   - Section 23 FAQs cycle 10 unique questions **10 times** (Q001–Q100) with incremented clause codes (`WLTH-POL-001..100`, `PAY-SOP-001..100`, `CC-RULE-001..100`, `SAV-RULE-001..100`, `PL-REG-001..100`, `SEC-POL-001..100`).
   - Naive chunking floods `top_k=4/5` with duplicate copies of the same FAQ, crowding out primary policy sections and tables. Our pipeline canonicalizes identical normalized content while recording the full list of clause codes and occurrences in metadata (`duplicate_count`, `policy_codes`).
4. **Source-document typos preserved verbatim (never guessed/altered):**
   - `sample_4.pdf` Section 4–20 table (`SAV-OPS-*03`, Contactless Tap): Daily Limit literally reads `■5,00,0` (visually confirmed on p.2). Preserved verbatim as `₹5,00,0` with a data-quality note.
   - `sample_5.pdf` Section 21 table (Loan Cancellation / Reversal Fee): literally reads `■1,00,0 + Interest accrued during cooling days` (visually confirmed on p.9). Preserved verbatim as `₹1,00,0`.
5. **Internal cross-reference / TOC mismatches:**
   - `sample_1.pdf`: TOC lists Section 21 (Interest Rate Matrix) which is absent from the body (rates appear in Section 1).
   - `sample_2.pdf`: TOC lists Section 22 (Dispute Arbitration) which is absent from the body.
   - `sample_3.pdf`: TOC lists Section 22 (Reward Points Matrix) which is absent from the body.
   - `sample_4.pdf`: TOC lists Section 22 (EFT Limits & Cutoff Times) which is absent from the body.
   - `sample_5.pdf`: FAQs cite `Section 4.2` for foreclosure and `Section 4.1` for part-prepayment, whereas the body places them in **Section 6.2** and **Section 6.1** (Section 4.2 is actually Processing Fees). Also e-mandate registration fee reads `₹150 to ₹400` in Section 4.2 vs `₹150 - ₹350` in Section 21, and `PL-MICRO` lists 18-month tenure in Section 3 while FAQ Q009 omits 18 months.
   - `sample_6.pdf`: TOC lists Sections 21 and 22, which are absent from the body (fraud policy is in Section 5 and Video KYC in Section 3).
6. **Subtle nuance — explicit exclusions vs unanswerables:**
   - `sample_1.pdf` Section 22 explicitly states FinBase does **NOT** offer cryptocurrency, agricultural farmland loans, intraday stock tips, or chit funds. Those queries **must be answered** (grounded refusal citing Section 22).
   - Topics absent from all 6 PDFs (e.g., 30-year home loans, car loans, education loans, NRE/NRO deposits, stock brokerage fees) **must abstain** due to insufficient knowledge-base evidence.

## 5. System Architecture

```mermaid
flowchart TB
    subgraph Ingestion ["Offline / Startup Ingestion Pipeline"]
        PDFs["6 FinBase PDFs<br/>(data/sample_1..6.pdf)"] --> Loader["PyMuPDF Loader & Table Extractor<br/>(ingestion/pdf_loader.py)"]
        Loader --> Pre["Preprocessor<br/>Glyph repair, markdown strip,<br/>discrepancy detection<br/>(preprocessing/cleaner.py)"]
        Pre --> Chunk["Section- & Table-Aware Chunker<br/>Canonical dedup + clause lineage<br/>(chunking/chunker.py)"]
        Chunk --> Emb["SentenceTransformer Embedder<br/>all-MiniLM-L6-v2 (384-d)<br/>(embeddings/embedder.py)"]
        Emb --> Chroma["ChromaDB Persistent Store<br/>SHA-256 hash-tracked index<br/>(vectorstore/chroma_store.py)"]
        Chunk --> BM25["BM25 Keyword Index<br/>(retrieval/hybrid_retriever.py)"]
    end

    subgraph Runtime ["Online Query Pipeline"]
        UI["React + Vite Frontend<br/>(FinBase Support UI)"] -->|POST /api/chat| API["FastAPI Backend<br/>(api/routes.py)"]
        API --> Mem["Conversation Memory<br/>+ Follow-up Query Rewriter<br/>(generation/memory.py)"]
        Mem --> Ret["Hybrid Retriever<br/>Dense (Chroma) + BM25 + RRF<br/>Category boost & threshold gate"]
        Chroma --> Ret
        BM25 --> Ret
        Ret --> Gate{"Score >= Threshold?"}
        Gate -->|No| Abstain["Controlled Abstention<br/>(no fabricated claims/citations)"]
        Gate -->|Yes| Gen["Grounded LLM Generator<br/>google-genai (gemini-helium)<br/>Prompt-injection hardened"]
        Gen --> Cite["Deterministic Citation Builder<br/>from retrieved chunk metadata"]
        Abstain --> API
        Cite --> API
        API --> UI
    end
```
