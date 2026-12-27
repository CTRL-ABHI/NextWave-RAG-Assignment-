import logging
import threading
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Thread-safe lazy loader for all-MiniLM-L6-v2 (PyTorch or lightweight ONNX)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", backend: str = "auto") -> None:
        self.model_name = model_name
        self.backend = backend.lower().strip()
        self._st_model = None
        self._onnx_fn = None
        self._active_backend: Optional[str] = None
        self._dimension: Optional[int] = None
        self._lock = threading.Lock()

    def _init_backend(self) -> None:
        if self._active_backend is not None:
            return
        with self._lock:
            if self._active_backend is not None:
                return

            use_onnx = self.backend == "onnx"
            if self.backend == "auto":
                try:
                    import sentence_transformers  # noqa: F401
                except ImportError:
                    use_onnx = True

            if use_onnx:
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

                logger.info("Loading lightweight ONNX embedding runtime (%s)", self.model_name)
                self._onnx_fn = ONNXMiniLM_L6_V2()
                self._dimension = 384
                self._active_backend = "onnx"
                logger.info("Loaded ONNX embedding runtime (dim=384)")
            else:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading SentenceTransformer embedding model: %s", self.model_name)
                self._st_model = SentenceTransformer(self.model_name)
                dim_fn = getattr(
                    self._st_model,
                    "get_embedding_dimension",
                    self._st_model.get_sentence_embedding_dimension,
                )
                self._dimension = int(dim_fn())
                self._active_backend = "sentence_transformers"
                logger.info(
                    "Loaded SentenceTransformer %s (dim=%d)", self.model_name, self._dimension
                )

    @property
    def dimension(self) -> int:
        self._init_backend()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Encode document chunks into L2-normalized float vectors."""
        if not texts:
            return []
        self._init_backend()

        if self._active_backend == "onnx":
            all_vecs: List[np.ndarray] = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                raw = np.asarray(self._onnx_fn(batch), dtype=np.float32)
                if raw.ndim == 1:
                    raw = raw.reshape(1, -1)
                norms = np.linalg.norm(raw, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                all_vecs.append(raw / norms)
            arr = np.vstack(all_vecs)
        else:
            vectors = self._st_model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)

        if self._dimension and arr.shape[1] != self._dimension:
            raise ValueError(
                f"Unexpected embedding dimension {arr.shape[1]}; expected {self._dimension}."
            )
        return arr.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Encode a single customer query with the same model and normalization."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        return self.embed_documents([cleaned], batch_size=1)[0]
