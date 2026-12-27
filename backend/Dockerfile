FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY backend/requirements.txt /app/backend/requirements.txt
# Install CPU-only PyTorch wheel first to keep the container image lean.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

COPY data/ /app/data/
COPY scripts/ /app/scripts/
COPY backend/app/ /app/backend/app/

WORKDIR /app/backend

ENV DATA_DIR=/app/data \
    VECTOR_DB_PATH=/app/backend/vector_store \
    PORT=8000

EXPOSE 8000

# Pre-build embeddings only if desired via build args; by default AUTO_INDEX_ON_STARTUP builds cleanly.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
