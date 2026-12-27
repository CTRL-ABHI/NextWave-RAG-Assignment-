# Submission Checklist & 5-Minute Video Presentation Outline

## 1. Required ARTH Deliverables

1. **GitHub Repository URL** — Public repository containing source code, `data/sample_1..6.pdf`, `README.md`, architecture docs, `.env.example` files, evaluation dataset/results, and Docker/deploy configs (NO `.env`, NO API keys, NO `backend/vector_store/`, NO `ARTH Task/` handouts).
2. **Publicly Accessible Application URL** — Deployed React frontend connected to the deployed FastAPI backend (verify live in an incognito browser across all 6 categories, citations, follow-ups, and an unanswerable question).
3. **5-Minute Explanation Video URL** — Maximum 5:00 duration, publicly accessible link (YouTube unlisted/public or Drive anyone-with-link).

## 2. Suggested Git Commit Sequence

```bash
git init
git add .gitignore README.md docs/ data/
git commit -m "Initialize project structure, datasets, and architecture documentation"

git add backend/requirements.txt backend/.env.example backend/app/core backend/app/schemas backend/app/utils
git commit -m "Add backend configuration, logging, constants, and Pydantic schemas"

git add backend/app/ingestion backend/app/preprocessing backend/app/chunking scripts/ingest.py
git commit -m "Implement table-aware PDF ingestion, INR glyph repair, and canonical chunking"

git add backend/app/embeddings backend/app/vectorstore backend/app/retrieval
git commit -m "Add SentenceTransformer embeddings, persistent ChromaDB, and hybrid RRF retriever"

git add backend/app/generation backend/app/api backend/app/main.py
git commit -m "Implement grounded Gemini generation, conversation memory, and FastAPI endpoints"

git add frontend/
git commit -m "Build responsive FinBase React customer support interface"

git add backend/app/evaluation backend/tests
git commit -m "Add 28-question RAG evaluation pipeline, ablations, and pytest suite"

git add backend/Dockerfile frontend/Dockerfile frontend/nginx.conf docker-compose.yml render.yaml
git commit -m "Add Docker and cloud deployment configuration"
```

## 3. Five-Minute Video Outline (Strict <= 5:00)

| Timestamp | Segment | What to Show & Say |
| --- | --- | --- |
| **0:00–0:30** | Problem Understanding | FinBase AI Customer Support Assistant over 6 official October 2026 policy PDFs (152 pages). Explain why a generic LLM fails (invents banking terms/fees) and why grounded RAG with citations and abstention is required. |
| **0:30–1:15** | System Architecture | Show the Mermaid diagram in `README.md`. Walk through offline/startup ingestion vs online query flow (FastAPI → Memory/Query Rewrite → Hybrid Retriever → Threshold Gate → Gemini → Deterministic Citations → React UI). |
| **1:15–2:00** | Data Quality & Chunking | Highlight the 3 real dataset discoveries: (1) missing INR glyph `■` repaired to `₹` after visual inspection, (2) table rows serialized with column labels and carried headers across page breaks, (3) 10x repeated FAQ/template clauses canonicalized while keeping clause codes in metadata. Also mention preserving source typos verbatim (`₹5,00,0`, `₹1,00,0`) and TOC gaps. |
| **2:00–2:40** | Retrieval & Grounded Generation | `all-MiniLM-L6-v2` (384-d, free/local) + ChromaDB cosine space + BM25 fused via Reciprocal Rank Fusion (RRF), soft category boost, cosine similarity threshold gate, and `google-genai` Interactions API (`gemini-helium`) with `[INSUFFICIENT_CONTEXT]` sentinel + prompt-injection delimiters + backend-constructed citations. |
| **2:40–3:20** | Evaluation Results | Open the `Eval` tab or `README.md` table. Walk through the 28-question ground-truth suite across all 6 PDFs + exclusions + unanswerables, and show the actual measured ablation comparing naive non-deduped dense vs canonical hybrid RRF (Precision@K, Recall@K, MRR, Doc Hit Rate). |
| **3:20–4:30** | Live Application Demo | Ask 4 live questions: (1) FD senior citizen rate (`sample_1.pdf`) + follow-up `"What about premature withdrawal?"`, (2) Failed UPI reversal & SLA (`sample_2.pdf`), (3) Personal loan foreclosure at 18 months (`sample_5.pdf`), (4) Explicit exclusion (`crypto/farmland` → `sample_1.pdf` Sec 22) OR unanswerable (`30-year home loan` → clean abstention with zero citations). Expand verified source cards to show page, section, policy code, and similarity score. |
| **4:30–5:00** | Trade-offs & Future Work | Explain why we skipped LangChain bloat, kept ChromaDB local with hash-tracked rebuild, and chose `all-MiniLM-L6-v2` for fast CPU deployment. Future improvements: cross-encoder reranking, persistent Redis/Postgres session history, streaming SSE tokens, automated LLM-as-judge CI checks, and human escalation ticket handoff. |
