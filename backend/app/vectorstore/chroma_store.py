import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.chunking.chunker import DocumentChunk, chunk_document
from app.core.config import Settings
from app.embeddings.embedder import EmbeddingService
from app.ingestion.pdf_loader import load_pdf
from app.preprocessing.cleaner import preprocess_document
from app.utils.text_utils import sha256_file

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "index_manifest.json"


@dataclass
class StoredChunk:
    chunk_id: str
    text: str
    metadata: Dict[str, object]
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    retrieval_method: str = "dense"


class ChromaVectorStore:
    """Persistent ChromaDB wrapper with SHA-256 manifest-based idempotent indexing."""

    def __init__(self, settings: Settings, embedder: EmbeddingService) -> None:
        self.settings = settings
        self.embedder = embedder
        self.persist_dir: Path = settings.resolved_vector_db_path
        self.collection_name: str = settings.collection_name
        self.manifest_path: Path = self.persist_dir / MANIFEST_FILENAME

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_manifest(self) -> Dict:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read index manifest, will rebuild: %s", exc)
            return {}

    def _save_manifest(self, manifest: Dict) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _current_config_signature(self) -> Dict[str, object]:
        return {
            "embedding_model": self.settings.embedding_model,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "deduplicate_chunks": self.settings.deduplicate_chunks,
        }

    def count(self) -> int:
        return int(self._collection.count())

    def get_manifest(self) -> Dict:
        return self._load_manifest()

    def reset_collection(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()
        if self.manifest_path.exists():
            self.manifest_path.unlink()

    def index_directory(
        self,
        data_dir: Optional[Path] = None,
        force_reindex: bool = False,
    ) -> Dict[str, object]:
        """Ingest and index PDFs idempotently; checks SHA-256 before expensive PDF parsing."""
        target_dir = data_dir or self.settings.resolved_data_dir
        if not target_dir.exists():
            raise FileNotFoundError(f"Data directory does not exist: {target_dir}")
        pdf_files = sorted(target_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in: {target_dir}")

        manifest = self._load_manifest()
        existing_docs: Dict[str, Dict] = manifest.get("documents", {})
        config_sig = self._current_config_signature()
        config_changed = manifest.get("config") != config_sig

        current_filenames = {path.name for path in pdf_files}
        removed_files = set(existing_docs.keys()) - current_filenames

        needs_full_reset = force_reindex or config_changed or self.count() == 0
        if needs_full_reset:
            logger.info(
                "Full re-index triggered (force=%s, config_changed=%s, existing_chunks=%d)",
                force_reindex,
                config_changed,
                self.count(),
            )
            self.reset_collection()
            existing_docs = {}
        elif removed_files:
            for removed in removed_files:
                logger.info("Removing chunks for deleted document: %s", removed)
                self._collection.delete(where={"source_document": removed})
                existing_docs.pop(removed, None)

        updated_docs: Dict[str, Dict] = dict(existing_docs)
        docs_processed = 0
        chunks_added = 0

        for pdf_path in pdf_files:
            filename = pdf_path.name
            prev = existing_docs.get(filename)
            file_hash = sha256_file(pdf_path)

            if (
                not needs_full_reset
                and prev is not None
                and prev.get("content_hash") == file_hash
            ):
                logger.info("Skipping unchanged document (hash match): %s", filename)
                continue

            raw_doc = load_pdf(pdf_path)
            if prev is not None:
                logger.info("Re-indexing modified document: %s", filename)
                self._collection.delete(where={"source_document": filename})

            cleaned = preprocess_document(raw_doc)
            chunks = chunk_document(
                cleaned,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                deduplicate=self.settings.deduplicate_chunks,
            )
            self._upsert_chunks(chunks)

            updated_docs[filename] = {
                "source_document": filename,
                "document_title": cleaned.document_title,
                "document_code": cleaned.document_code,
                "document_category": cleaned.document_category,
                "category_label": cleaned.category_label,
                "effective_date": cleaned.effective_date,
                "page_count": cleaned.page_count,
                "chunk_count": len(chunks),
                "content_hash": raw_doc.content_hash,
                "rupee_glyphs_repaired": cleaned.rupee_glyphs_repaired,
                "data_quality_notes": cleaned.data_quality_notes,
            }
            docs_processed += 1
            chunks_added += len(chunks)
            del raw_doc, cleaned, chunks
            gc.collect()

        total_chunks = self.count()
        new_manifest = {
            "config": config_sig,
            "total_documents": len(updated_docs),
            "total_chunks": total_chunks,
            "documents": updated_docs,
        }
        self._save_manifest(new_manifest)

        logger.info(
            "Indexing complete: %d doc(s) updated, %d chunk(s) added, %d total docs, %d total chunks",
            docs_processed,
            chunks_added,
            len(updated_docs),
            total_chunks,
        )
        return new_manifest

    def _upsert_chunks(self, chunks: List[DocumentChunk], batch_size: int = 64) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts, batch_size=32)

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embeddings[start : start + batch_size],
                metadatas=[c.metadata for c in batch],
            )

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        category_filter: Optional[str] = None,
    ) -> List[StoredChunk]:
        """Run cosine similarity search against ChromaDB and convert distance to similarity."""
        total = self.count()
        if total == 0:
            return []

        query_vec = self.embedder.embed_query(query)
        where_clause = {"document_category": category_filter} if category_filter else None
        n_results = min(top_k, total)

        results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        hits: List[StoredChunk] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine space returns distance = 1 - cosine_similarity.
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                StoredChunk(
                    chunk_id=chunk_id,
                    text=doc_text or "",
                    metadata=dict(meta or {}),
                    dense_score=cosine_sim,
                    retrieval_method="dense",
                )
            )
        return hits

    def get_all_chunks(self) -> List[StoredChunk]:
        """Fetch all stored chunks and metadata (used to initialize the BM25 index)."""
        total = self.count()
        if total == 0:
            return []
        raw = self._collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        return [
            StoredChunk(chunk_id=cid, text=text or "", metadata=dict(meta or {}))
            for cid, text, meta in zip(ids, docs, metas)
        ]

    def get_indexed_documents(self) -> List[Dict]:
        manifest = self._load_manifest()
        docs_map = manifest.get("documents", {})
        return [docs_map[key] for key in sorted(docs_map.keys())]


def build_ephemeral_collection(
    chunks: List[DocumentChunk],
    embedder: EmbeddingService,
    collection_name: str = "eval_temp",
) -> Tuple[chromadb.ClientAPI, chromadb.Collection]:
    """Build an in-memory Chroma collection for reproducible evaluation ablations."""
    client = chromadb.EphemeralClient(
        settings=ChromaSettings(anonymized_telemetry=False)
    )
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    if chunks:
        texts = [c.text for c in chunks]
        embeddings = embedder.embed_documents(texts, batch_size=32)
        for start in range(0, len(chunks), 64):
            batch = chunks[start : start + 64]
            collection.add(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embeddings[start : start + 64],
                metadatas=[c.metadata for c in batch],
            )
    return client, collection
