FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install lightweight runtime dependencies (ONNX MiniLM-L6-v2 via chromadb; no PyTorch/CUDA bloat).
COPY backend/requirements-deploy.txt /app/backend/requirements-deploy.txt
RUN pip install --no-cache-dir -r /app/backend/requirements-deploy.txt

COPY data/ /app/data/
COPY scripts/ /app/scripts/
COPY backend/app/ /app/backend/app/

WORKDIR /app/backend

ENV DATA_DIR=/app/data \
    VECTOR_DB_PATH=/app/backend/vector_store \
    EMBEDDING_BACKEND=onnx \
    PORT=8000

# Pre-download ONNX MiniLM-L6-v2 weights and pre-index all 6 PDFs during build
# so container startup is <2s and runtime stays well under 512 MiB RAM.
RUN python /app/scripts/ingest.py --force

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
