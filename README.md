# FinBase AI Customer Support Assistant (Grounded RAG)

An end-to-end, citation-verified FinTech customer support assistant built with **Python**, **FastAPI**, **PyMuPDF**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **ChromaDB**, **BM25 + Reciprocal Rank Fusion**, **Google Gemini (`google-genai`)**, and **React + Vite**.

---

## 1. Project Overview

FinBase customers ask questions about fixed deposits, UPI limits and auto-reversals, credit card fees and rewards, savings account interest slabs, personal loan eligibility and foreclosure charges, and KYC/security policies. This application answers those questions **strictly from the six supplied FinBase policy PDFs (152 pages, effective October 1, 2026)**, attaches backend-verified document/page/section citations to every grounded answer, handles multi-turn follow-up questions, and safely abstains instead of hallucinating when supporting information is absent.

## 2. Problem Statement

Generic LLM chatbots answer financial questions using pretrained knowledge, which risks fabricating interest rates, foreclosure charges, eligibility thresholds, or regulatory timelines. For FinTech support, a useful assistant must:

1. Retrieve exact policy clauses and numerical tables from official documentation.
2. Preserve currency values (`₹`), percentages, GST clauses, timelines (`T+2 business days` vs calendar days), and conditions accurately.
3. Attach traceable source references generated from actual retrieval metadata (never LLM-guessed citations).
4. Distinguish **explicit policy exclusions** (e.g., FinBase does *not* offer crypto) from **missing information** (e.g., 30-year home loans) and refuse unsupported queries safely.
5. Demonstrate measurable retrieval quality and groundedness through a reproducible evaluation pipeline.

## 3. Features

- **Table-aware PDF ingestion** using PyMuPDF (`page.find_tables()`) with multi-page header carry-forward and vertical reading-order serialization.
- **Data-quality repair & audit**: Repairs 689 corrupted INR currency prefixes (`I` / `■` → `₹`), strips literal Markdown markers, excludes misleading TOC links, and flags source-document typos verbatim without silently modifying values.
- **Section-aware chunking & canonical deduplication**: Keeps headings, tables, and FAQ Q+A pairs intact while collapsing repeated template/FAQ clauses (`946 → 141` canonical chunks) and preserving clause-code lineage in metadata.
- **Idempotent hash-tracked vector store**: Persistent ChromaDB (`hnsw:space: cosine`) skips unchanged PDFs in `< 1s` on startup using SHA-256 hashes before parsing PDFs.
- **Hybrid retrieval (Dense + BM25 + RRF)**: Fuses semantic cosine similarity with BM25 lexical matching (catching codes like `U69`, `PL-MICRO`, `15G/15H`), with soft category boosting, optional category filtering, and authoritative chunk-type prioritization.
- **Dual-layer hallucination prevention**: Cosine similarity threshold gate (`0.32`) blocks off-domain queries immediately; grounded Gemini system prompt with `[INSUFFICIENT_CONTEXT]` sentinel catches in-domain unsupported products.
- **Prompt-injection resilience**: Wraps retrieved context, conversation hint, and customer question in explicit XML-style data delimiters.
- **Deterministic source citations**: Constructed exclusively from retrieved ChromaDB metadata (filename, page, section, policy code, effective date, cosine match %, excerpt).
- **Session conversation memory & follow-up rewriting**: Resolves elliptical follow-ups (e.g., *"What about senior citizens?"*) while keeping conversation history strictly out of factual context.
- **Responsive, accessible React + Vite UI**: FinBase branding, dark/light theme support, IME-safe Enter-to-submit composer, live backend health pills, category filters, indexed policy inspector, and live evaluation metrics tab.
- **Reproducible evaluation & ablation suite**: 28 verified ground-truth questions across all 6 PDFs, cross-document queries, explicit exclusions, and unanswerable questions.

## 4. Technology Stack

| Layer | Technology | Rationale |
| --- | --- | --- |
| Backend | Python 3.11+ (tested on 3.14.7), FastAPI, Pydantic v2 | Clean async-ready REST API, automatic OpenAPI docs (`/docs`), strict request/response validation. |
| PDF Extraction | PyMuPDF (`pymupdf>=1.25`) | Fast text/block extraction + table bounding boxes to preserve column alignment without duplicating table prose. |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, 384-d) | Lightweight, CPU-friendly, zero paid embedding API dependency, strong semantic recall for policy QA. |
| Vector Database | ChromaDB (`chromadb>=0.6`, persistent cosine HNSW) | Zero-ops local persistence with metadata filtering; paired with SHA-256 manifest for idempotent re-indexing. |
| Lexical Search | `rank-bm25` (`BM25Okapi`) | Exact matching for response codes (`U69`), form names (`15G`/`15H`), slab codes (`PL-MICRO`), and INR amounts. |
| LLM | Google Gemini (`google-genai>=3.8`, `gemini-helium`) | Current Interactions API (`store=False`, `thinking_level: low`) for fast, low-cost grounded synthesis. |
| Frontend | React 18, Vite 6, plain CSS | Clean, minimal, accessible UI with zero unnecessary framework overhead. |
| Evaluation & Testing | NumPy, Pandas, Pytest, HTTPX | Measured IR metrics, ablation tables, unit tests, and FastAPI `TestClient` integration tests. |
| Deployment | Docker, Docker Compose, Render (`render.yaml`), Vercel (`vercel.json`) | Reproducible local and cloud deployment. |

> **Why no LangChain?** The official ARTH assignment permits candidate-chosen tools. Direct, modular Python keeps the retrieval, deduplication, RRF fusion, and citation logic transparent, inspectable, lightweight, and easy to debug and explain.

## 5. System Architecture

```mermaid
flowchart TB
    subgraph Ingestion ["Offline / Startup Ingestion Pipeline"]
        PDFs["6 FinBase PDFs<br/>(data/sample_1..6.pdf)"] --> Hash{"SHA-256 Match<br/>in Manifest?"}
        Hash -->|Yes| Skip["Skip Parse (~1s startup)"]
        Hash -->|No| Loader["PyMuPDF Loader & Table Extractor<br/>(ingestion/pdf_loader.py)"]
        Loader --> Pre["Preprocessor<br/>I/■→₹ repair, markdown strip,<br/>TOC & typo audit<br/>(preprocessing/cleaner.py)"]
        Pre --> Chunk["Section- & Table-Aware Chunker<br/>Canonical dedup + clause lineage<br/>(chunking/chunker.py)"]
        Chunk --> Emb["all-MiniLM-L6-v2 Embedder<br/>(384-d L2-normalized)<br/>(embeddings/embedder.py)"]
        Emb --> Chroma["ChromaDB Persistent Store<br/>(vectorstore/chroma_store.py)"]
        Skip --> BM25["BM25 Keyword Index<br/>(retrieval/hybrid_retriever.py)"]
        Chroma --> BM25
    end

    subgraph Runtime ["Online Query Pipeline"]
        UI["React + Vite Frontend"] -->|POST /api/chat| API["FastAPI Backend<br/>(api/routes.py)"]
        API --> Mem["Conversation Memory<br/>+ Follow-up Rewriter<br/>(generation/memory.py)"]
        Mem --> Ret["Hybrid Retriever<br/>Dense + BM25 + RRF<br/>+ Soft Category Boost"]
        Chroma --> Ret
        BM25 --> Ret
        Ret --> Gate{"Best Cosine >= 0.32?"}
        Gate -->|No| Abstain["Controlled Abstention<br/>(No citations attached)"]
        Gate -->|Yes| LLM["Grounded Gemini Call<br/>google-genai Interactions API<br/>([INSUFFICIENT_CONTEXT] check)"]
        LLM -->|Insufficient| Abstain
        LLM -->|Grounded| Cite["Deterministic Citation Builder<br/>from chunk metadata"]
        Abstain --> API
        Cite --> API
        API --> UI
    end
```

See [docs/REQUIREMENTS_AND_ARCHITECTURE.md](docs/REQUIREMENTS_AND_ARCHITECTURE.md) for the full requirement checklist and conflict resolution log.

## 6. RAG Pipeline Explanation

1. **Ingestion (`ingestion/pdf_loader.py`)**: Extracts document-level header metadata (title, code, effective date, authority) and walks each page in vertical order, separating prose blocks from detected table bounding boxes. Multi-page continuation tables inherit column headers from the prior page.
2. **Preprocessing (`preprocessing/cleaner.py`)**: Repairs missing-glyph INR currency prefixes, strips literal `**` and `` ` `` markers, joins wrapped prose lines while keeping headings/bullets/table rows intact, drops Table of Contents links, and logs missing TOC sections and malformed source figures.
3. **Chunking (`chunking/chunker.py`)**: Splits along document sections, subsections, tables, and atomic FAQ items (`Q001`–`Q100`). Prepends `[Category | File | Section]` to every chunk for embedding context. Collapses repeated operational templates and cycled FAQs into canonical entries while recording repetition counts and policy codes.
4. **Embeddings & Storage (`embeddings/embedder.py`, `vectorstore/chroma_store.py`)**: Encodes chunks once with L2-normalized `all-MiniLM-L6-v2` vectors (384-d) and stores them in ChromaDB (`hnsw:space: cosine`). Re-indexing triggers only when a PDF's SHA-256 hash or indexing config changes.
5. **Hybrid Retrieval (`retrieval/hybrid_retriever.py`)**: Combines Chroma cosine search and `BM25Okapi` via Reciprocal Rank Fusion (`rrf_k=60`), applies a gentle prior for authoritative policy/table/exclusion chunks over synthetic FAQ echoes, and gates clearly off-domain queries using the best dense cosine similarity (`>= 0.32`).
6. **Grounded Generation (`generation/llm_service.py`)**: Passes formatted excerpts inside `<context>` delimiters to `gemini-helium` using the current `google-genai` Interactions API (`store=False`). Citations are built deterministically in Python from retrieved chunk metadata—never generated by the LLM.

## 7. Dataset Description

All six supplied PDFs reside in `data/`, carry **Effective Date: October 1, 2026**, and total **152 pages**:

| File | Document Title | Code | Category | Pages | Canonical Chunks | INR Glyphs Repaired |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `sample_1.pdf` | FinBase Fixed Deposits & Wealth Products Master Guidelines | `FB-POL-FDW-2026-V3` | `fixed_deposits_wealth` | 25 | 23 | 121 |
| `sample_2.pdf` | FinBase Payments, UPI & Refund Settlement SOP | `FB-SOP-PAY-2026-V4` | `payments_upi` | 25 | 21 | 49 |
| `sample_3.pdf` | FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement | `FB-POL-CC-2026-V5` | `credit_cards` | 26 | 26 | 145 |
| `sample_4.pdf` | FinBase Digital Savings Accounts & Banking Operations Manual | `FB-POL-SAV-2026-V3` | `savings_banking` | 25 | 22 | 238 |
| `sample_5.pdf` | FinBase Personal Loans Master Policy & Operational Manual | `FB-POL-PL-2026-V4` | `personal_loans` | 26 | 28 | 88 |
| `sample_6.pdf` | FinBase KYC Verification, Compliance & Security Master Document | `FB-POL-KYC-SEC-2026-V5` | `kyc_security` | 25 | 21 | 48 |
| **Total** | | | | **152** | **141** | **689** |

### Real Data-Quality Findings Discovered During Inspection

1. **Corrupted INR symbol (`I` / `■` → `₹`)**: Visually confirmed on rendered PDF pages that the embedded font lacked the `₹` glyph (rendered as `■`), and PyMuPDF's ToUnicode CMap mapped it to ASCII `'I'` (`0x49`, e.g., `I1,000`, `I50,00,000`). Auditing every `I<digit>` match across all 152 pages confirmed **689 occurrences with zero non-currency false positives**; repaired with `(?<![A-Za-z])I(?=\d)` so codes like `API2` are unaffected.
2. **Repeated synthetic templates & FAQs**: Operational clauses (`§§4–20`/`6–20`/`7–20`) and FAQ directories (`Q001–Q100`, 10 unique questions repeated 10× each) heavily duplicate content. Canonical deduplication collapsed `946 → 141` chunks (`85%` reduction) while preserving clause-code lineage and repetition counts.
3. **Source typos preserved verbatim (flagged, never guessed)**:
   - `sample_4.pdf` (`SAV-OPS-*03` Contactless Tap Daily Limit): reads `₹5,00,0` in the original PDF.
   - `sample_5.pdf` Section 21 (Loan Cancellation / Reversal Fee): reads `₹1,00,0 + Interest accrued during cooling days` in the original PDF.
4. **TOC & cross-reference mismatches**: `sample_1` omits body Section 21; `sample_2`, `sample_3`, and `sample_4` omit body Section 22; `sample_6` omits body Sections 21 and 22; `sample_5` FAQs reference `Section 4.2`/`4.1` for foreclosure/part-prepayment while the actual body places them in **Section 6.2/6.1** (and Section 4.2 is Processing Fees; e-mandate fee reads `₹150–₹400` in Section 4.2 vs `₹150–₹350` in Section 21).

## 8. Preprocessing Strategy

- Currency repair (`I` / `■` / `\ufffd` before digits → `₹`)
- Literal Markdown stripping (`**bold**`, `` `code` ``)
- Soft line-wrap joining that preserves headings, bullets, numbered clauses, FAQs, and table rows
- TOC removal (prevents generic TOC titles and missing-section references from polluting vector search)
- Automated anomaly detection for missing TOC sections and unusual Indian comma grouping (`₹\d,\d{2},\d(?!\d)`)

## 9. Chunking Strategy

- **Structure-first**: Splits on `Section N:`, `N.N` subsections, table blocks, and `QNNN:` FAQs—never slicing an FAQ question from its answer or a table row from its column names.
- **Configured defaults**: `CHUNK_SIZE=900`, `CHUNK_OVERLAP=120`, `DEDUPLICATE_CHUNKS=true`.
- **Metadata stored per chunk**: `source_document`, `document_title`, `document_code`, `document_category`, `category_label`, `effective_date`, `page_number`, `page_end`, `section`, `section_num`, `policy_code`, `faq_id`, `chunk_type`, `duplicate_count`, `related_codes`, `content_hash`, `doc_content_hash`.

## 10. Embedding Model

- Model: **`all-MiniLM-L6-v2`** (384 dimensions, L2-normalized embeddings).
- Loaded lazily once per process (thread-safe singleton).
- Query and document vectors share the exact same model and normalization.

## 11. Vector Database

- **ChromaDB** persistent local store at `backend/vector_store/` using cosine HNSW space (`distance = 1 - cosine_similarity`).
- Tracked by `backend/vector_store/index_manifest.json` storing per-PDF SHA-256 hashes, config signature, repair counts, and data-quality notes.
- Unchanged startup skips parsing completely (**0.986 s** verified).

## 12. Retrieval Strategy

- Dense cosine similarity search (`ChromaDB`) + sparse lexical search (`BM25Okapi`) fused via **Reciprocal Rank Fusion** (`rrf_k = 60`).
- Soft category cue boosting (never hard-excludes other PDFs during cross-document queries).
- Explicit category filter when the user selects a product topic in the sidebar.
- Authoritative chunk-type prior (`exclusion: 1.12`, `policy/table: 1.08`, `faq: 0.96`, `operational_template: 0.92`, `annexure: 0.85`).
- Top-K default: **`5`** (chosen to maximize multi-condition and cross-document recall).

## 13. LLM Integration

- SDK: **`google-genai` >= 3.8.0** (current Interactions API; legacy `google-generativeai` is not used).
- **Default model**: **`gemini-3.5-flash-lite`** (`thinking_level="minimal"`, configurable via `GEMINI_MODEL`). Benchmarked at ~1.0–1.8s per RAG response vs >48s for heavier thinking models on this workload.
- Config: `store=False`, `thinking_level="low"`, `max_output_tokens=1024`, configurable timeout.
- Errors from `google.genai.errors.APIError` or missing `GEMINI_API_KEY` return clean HTTP `502`/`503` messages without exposing keys or stack traces.

## 14. Hallucination Prevention

1. **Layer 1 — Cosine relevance gate (`>= 0.32`)**: Immediately abstains on off-domain queries (e.g., Tokyo weather `0.191`, Python quicksort `0.050`).
2. **Layer 2 — Grounded prompt + `[INSUFFICIENT_CONTEXT]` sentinel**: Catches in-domain unanswerable product mismatches (e.g., 30-year home loan `0.678`, NRE USD FD `0.643`) where lexical/vector similarity against personal loans or FDs is deceptively high.
3. **Explicit exclusion handling**: Distinguishes missing documentation from explicit policy refusals (`sample_1.pdf` Section 22 for crypto/farmland loans/intraday tips/chit funds).
4. **Prompt-injection protection**: Customer questions, history hints, and retrieved text are fenced as untrusted data inside `<context>`, `<conversation_context>`, and `<customer_question>`.
5. **Deterministic citations**: Source cards are built strictly from ChromaDB metadata, never from LLM text. Abstentions return `sources: []`.
6. **Numerical fidelity rules**: Preserves exact INR figures, percentages, GST clauses, business vs calendar day distinctions, and flags conflicting clauses when encountered.

## 15. API Documentation

Interactive OpenAPI/Swagger UI is available at `http://localhost:8000/docs` when running the backend.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service banner & links. |
| `GET` | `/health` | Readiness probe: indexed docs/chunks, embedding model, LLM configuration flag, hybrid flag. |
| `GET` | `/api/sources` | List all indexed PDFs, codes, page/chunk counts, SHA-256 prefixes, and data-quality notes. |
| `POST` | `/api/chat` | Run grounded RAG chat with optional `conversation_id`, `category_filter`, and `top_k`. |
| `DELETE` | `/api/conversations/{conversation_id}` | Clear session conversation history. |
| `GET` | `/api/evaluation` | Return the latest measured evaluation JSON report (`404` if not generated yet). |

### Example `POST /api/chat`

Request:
```json
{
  "question": "What is the foreclosure charge if I close my personal loan in 18 months?",
  "conversation_id": "demo-session-1"
}
```

Response schema:
```json
{
  "answer": "...",
  "conversation_id": "demo-session-1",
  "standalone_query": "What is the foreclosure charge if I close my personal loan in 18 months?",
  "sources": [
    {
      "document": "sample_5.pdf",
      "document_title": "FinBase Personal Loans Master Policy & Operational Manual",
      "document_code": "FB-POL-PL-2026-V4",
      "category": "Personal Loans",
      "section": "Section 6.2: Foreclosure Charges & Rules",
      "page": 3,
      "policy_code": "FB-POL-PL-2026-V4",
      "effective_date": "October 1, 2026",
      "relevance_score": 0.736,
      "retrieval_method": "hybrid",
      "excerpt": "...",
      "duplicate_count": 1
    }
  ],
  "grounded": true,
  "abstained": false,
  "confidence_score": 0.798,
  "latency_ms": 0.0,
  "model": "gemini-helium"
}
```

## 16. Installation Instructions

Prerequisites: **Python 3.11+**, **Node.js 18+ (LTS)**, and a **Gemini API key** from Google AI Studio.

```bash
# Backend
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Frontend (new terminal)
cd frontend
npm install
cp .env.example .env
```

## 17. Environment Variables

### `backend/.env`

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key (never commit real keys). |
| `GEMINI_MODEL` | `gemini-helium` | Gemini model ID for Interactions API. |
| `GEMINI_TIMEOUT_SECONDS` | `30` | HTTP timeout for LLM calls. |
| `GEMINI_MAX_OUTPUT_TOKENS` | `1024` | Max output token budget. |
| `GEMINI_THINKING_LEVEL` | `low` | Thinking depth (`low` balances speed & grounding). |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model name. |
| `VECTOR_DB_PATH` | `./vector_store` | ChromaDB persistence path. |
| `DATA_DIR` | `../data` | Directory containing the 6 PDFs. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `120` | Section-aware chunking parameters. |
| `DEDUPLICATE_CHUNKS` | `true` | Canonical deduplication of repeated templates/FAQs. |
| `TOP_K` | `5` | Number of retrieved context chunks. |
| `HYBRID_SEARCH_ENABLED` | `true` | Enable Dense + BM25 RRF fusion. |
| `MIN_COSINE_SIMILARITY` | `0.32` | Off-domain retrieval gate threshold. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed origins. |
| `AUTO_INDEX_ON_STARTUP` | `true` | Hash-verified auto-indexing on boot. |

### `frontend/.env`

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Backend base URL (leave blank in Docker/Nginx or Vite dev proxy). |

## 18. Running the Backend

```bash
# Optional manual (re-)index
python scripts/ingest.py --force

# Start FastAPI server
cd backend
uvicorn app.main:app --reload --port 8000
```

## 19. Running the Frontend

```bash
cd frontend
npm run dev
# Opens http://localhost:5173 (proxies /api and /health to 127.0.0.1:8000)
```

## 20. Evaluation Methodology

`backend/app/evaluation/test_questions.json` contains **28 verified questions** authored directly from the six supplied PDFs:

- 26 answerable questions spanning **direct factual**, **numerical**, **conditional**, **multi-condition**, **comparison**, **paraphrased**, **explicit exclusion** (`sample_1` §22), and **cross-document** (`sample_2` + `sample_6`).
- 2 in-domain **unanswerable** questions (`Q27`: 30-year home loan; `Q28`: NRE USD fixed deposit).

Metrics reported by `backend/app/evaluation/evaluate.py`:

- **Precision@K**, **Recall@K** (strict primary section-number match), **MRR**, **Document Hit Rate**
- **Average cosine similarity** for answerable vs unanswerable queries
- **End-to-end LLM eval** (`--with-llm`): keyword recall, exact numeric fidelity, citation accuracy, and unsupported-question abstention rate.

## 21. Actual Evaluation Results

Executed against the real 6 PDFs with `all-MiniLM-L6-v2` (saved in [results.json](backend/app/evaluation/results.json) and [retrieval_details.csv](backend/app/evaluation/retrieval_details.csv)):

### Retrieval Ablation Table (Measured)

| Configuration | Chunk Size / Overlap | Dedup | Top-K | Mode | Total Chunks | Precision@K | Recall@K | MRR | Doc Hit Rate | Avg Ans Sim | Avg Unans Sim | Threshold-Only Abstain |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `naive_no_dedup_700_dense_k4` | 700 / 100 | No | 4 | Dense | 946 | 0.250 | 0.590 | 0.692 | 0.981 | 0.701 | 0.670 | 0/2 |
| `dedup_700_dense_k4` | 700 / 100 | Yes | 4 | Dense | 148 | 0.327 | 0.782 | 0.821 | 0.981 | 0.699 | 0.661 | 0/2 |
| `dedup_900_120_dense_k5` | 900 / 120 | Yes | 5 | Dense | 141 | 0.292 | 0.833 | 0.821 | 0.981 | 0.698 | 0.661 | 0/2 |
| `dedup_900_120_hybrid_k3` | 900 / 120 | Yes | 3 | Hybrid RRF | 141 | **0.526** | 0.856 | **1.000** | 0.981 | 0.698 | 0.661 | 0/2 |
| **`dedup_900_120_hybrid_k5` (Selected)** | **900 / 120** | **Yes** | **5** | **Hybrid RRF** | **141** | 0.354 | **0.923** | **1.000** | **1.000** | 0.698 | 0.661 | 0/2 |
| `dedup_1200_150_hybrid_k5` | 1200 / 150 | Yes | 5 | Hybrid RRF | 141 | 0.354 | 0.923 | 1.000 | 1.000 | 0.697 | 0.661 | 0/2 |

### Key Measured Takeaways

1. **Deduplication drove the biggest leap**: Collapsing 10× repeated FAQs and template clauses reduced the index by **85%** (`946 → 141`) and jumped Recall@4 from **0.590 → 0.782** and MRR from **0.692 → 0.821**.
2. **Hybrid Dense + BM25 RRF achieved MRR 1.000**: Rank #1 hit on **all 26/26** answerable questions, with `k=5` reaching **100% document hit rate** (including cross-document `Q26`). The remaining 4 questions scored `0.5` under strict primary-section matching (`Q15`, `Q16`, `Q22`, `Q25`), yet manual inspection of `retrieval_details.csv` confirmed the required secondary facts were still present via `Section 21` tables or `Section 23` FAQs.
3. **Why dual-layer abstention is mandatory**: Off-domain questions clearly fail the `0.32` cosine gate (e.g., Tokyo weather `0.191`, quicksort `0.050`). In-domain unanswerables (`Q27` home loan `0.678`, `Q28` NRE USD FD `0.643`) score nearly as high as answerables (`0.698`) because they share banking vocabulary—proving a cosine threshold alone cannot block them. The grounded LLM `[INSUFFICIENT_CONTEXT]` check handles that second layer.
### End-to-End Live LLM Evaluation (Measured with `gemini-3.5-flash-lite`)

Executed across all 28 questions (`evaluate.py --llm-only`, saved in [results.json](backend/app/evaluation/results.json)):

| Metric | Measured Result |
| --- | --- |
| Model | `gemini-3.5-flash-lite` (`thinking_level="minimal"`) |
| Answer Keyword Recall | **96.3%** (`0.963`) |
| Exact Numeric Value Recall | **99.0%** (`0.990`) |
| Citation / Source Document Accuracy | **100.0%** (`1.000`) |
| Unsupported Question Abstention (`Q27`, `Q28`) | **2/2 (100%)** |
| Automated Pytest Suite (`backend/tests/`) | **16/16 passed** |
| Frontend Production Build (`vite build`) | **Passed** |

## 22. Deployment Instructions

### Option A: Docker Compose (Local or VPS)

```bash
cp backend/.env.example backend/.env   # Add your GEMINI_API_KEY
docker compose up --build
# Frontend: http://localhost:3000 | Backend: http://localhost:8000/docs
```

### Option B: Render (Backend) + Vercel (Frontend)

- **Backend (Render)**: Deploy from [render.yaml](render.yaml). Set `GEMINI_API_KEY` and `CORS_ORIGINS` (your Vercel URL) in Render's dashboard. Note: persistent disk mounts (`1 GB` for `vector_store/`) require a paid starter plan; on ephemeral instances, `AUTO_INDEX_ON_STARTUP=true` reliably rebuilds the 141-chunk Chroma index from the committed `data/*.pdf` files.
- **Frontend (Vercel)**: Import `frontend/` as the root directory (uses [frontend/vercel.json](frontend/vercel.json) SPA rewrite). Set `VITE_API_BASE_URL` to your deployed Render backend URL.
- **Public Deployment URL**: *Pending deployment with user's cloud credentials and `GEMINI_API_KEY`.*

## 23. Limitations

- Cloud deployment (Render + Vercel public URL) requires your hosting accounts and environment secrets.
- Conversation history is stored in-memory (resets on backend restart; not shared across multiple workers).
- Cold first-time PDF parsing across 152 pages takes ~105s (subsequent startups take `< 1s` via SHA-256 hash caching).
- The `sentence-transformers` + `torch` CPU runtime increases Docker image size and RAM footprint (~500–800 MB).
- Source typos in the original PDFs (`₹5,00,0` in `sample_4.pdf`, `₹1,00,0` in `sample_5.pdf`) and TOC/cross-reference mismatches are preserved verbatim and disclosed rather than silently rewritten.

## 24. Future Improvements

- Cross-encoder reranker (e.g., `bge-reranker-base`) on top-15 fused candidates for tighter precision at `k=3`.
- Redis or PostgreSQL-backed conversation memory with multi-worker support.
- Streaming SSE responses for lower perceived latency.
- Automated LLM-as-judge faithfulness grading in CI paired with regression alerts on `results.json`.
- Clickable PDF page previews highlighting the cited excerpt directly inside the React UI.
