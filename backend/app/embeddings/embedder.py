import logging
import threading
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Thread-safe lazy loader around SentenceTransformer embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None
        self._dimension: Optional[int] = None
        self._lock = threading.Lock()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
                    dim_fn = getattr(
                        self._model,
                        "get_embedding_dimension",
                        self._model.get_sentence_embedding_dimension,
                    )
                    self._dimension = int(dim_fn())
                    logger.info(
                        "Loaded embedding model %s (dim=%d)", self.model_name, self._dimension
                    )
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._get_model()
        assert self._dimension is not None
        return self._dimension

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Encode document chunks into L2-normalized float vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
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
