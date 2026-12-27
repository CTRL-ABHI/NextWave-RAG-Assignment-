"""CLI script to ingest FinBase PDFs into the persistent ChromaDB vector store.

Usage:
    python scripts/ingest.py
    python scripts/ingest.py --force
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.core.logging_config import setup_logging
from app.embeddings.embedder import EmbeddingService
from app.vectorstore.chroma_store import ChromaVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FinBase PDFs into ChromaDB.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Drop and rebuild the entire collection even if file hashes match.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override PDF source directory (defaults to settings.DATA_DIR).",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)

    embedder = EmbeddingService(model_name=settings.embedding_model)
    store = ChromaVectorStore(settings=settings, embedder=embedder)
    manifest = store.index_directory(data_dir=args.data_dir, force_reindex=args.force)

    print(
        json.dumps(
            {
                "total_documents": manifest["total_documents"],
                "total_chunks": manifest["total_chunks"],
                "config": manifest["config"],
                "documents": {
                    name: {
                        "category": info["document_category"],
                        "pages": info["page_count"],
                        "chunks": info["chunk_count"],
                        "rupee_glyphs_repaired": info["rupee_glyphs_repaired"],
                        "notes": info["data_quality_notes"],
                    }
                    for name, info in manifest["documents"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
