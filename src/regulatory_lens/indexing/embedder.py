"""Lazy-loaded Sentence Transformers wrapper returning L2-normalized float32 arrays."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from regulatory_lens.exceptions import ConfigurationError


class Embedder:
    """Thin lazy-loading wrapper over Sentence Transformers for dense retrieval.

    Neither ``torch`` nor ``sentence_transformers`` is imported at module import
    time or during construction. Outputs are validated, defensively L2-normalized,
    and returned as contiguous ``np.float32`` arrays compatible with
    ``VectorStore``.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        device: str = "cpu",
        batch_size: int = 32,
        cache_folder: Path | None = None,
        embedding_dim: int | None = None,
        _model: object | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if embedding_dim is not None and embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0 when provided, got {embedding_dim}")

        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._cache_folder = Path(cache_folder) if cache_folder is not None else None
        self._embedding_dim_hint = embedding_dim
        self._model: Any = _model
        self._discovered_dim: int | None = None

    def _validate_and_store_dim(self, model: Any) -> int:
        raw_dim = model.get_sentence_embedding_dimension()
        if not isinstance(raw_dim, int) or raw_dim <= 0:
            raise ConfigurationError(
                f"Embedding model {self._model_name!r} reported invalid dimension: {raw_dim!r}"
            )
        if self._embedding_dim_hint is not None and raw_dim != self._embedding_dim_hint:
            raise ConfigurationError(
                f"Embedding dimension mismatch for {self._model_name!r}: "
                f"hint={self._embedding_dim_hint}, model={raw_dim}"
            )
        self._discovered_dim = raw_dim
        return raw_dim

    def _get_model(self) -> Any:
        if self._model is not None:
            if self._discovered_dim is None:
                self._validate_and_store_dim(self._model)
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigurationError(
                "Optional dependency 'sentence-transformers' is required to load "
                f"embedding model {self._model_name!r}."
            ) from exc

        kwargs: dict[str, Any] = {"device": self._device}
        if self._cache_folder is not None:
            kwargs["cache_folder"] = str(self._cache_folder)

        try:
            loaded = SentenceTransformer(self._model_name, **kwargs)
        except Exception as exc:
            raise ConfigurationError(
                f"Failed to load embedding model {self._model_name!r} "
                f"(cache_folder={self._cache_folder}): {exc}"
            ) from exc

        self._model = loaded
        self._validate_and_store_dim(loaded)
        return loaded

    @property
    def embedding_dim(self) -> int:
        """Return the model's embedding dimension (loads model if not yet loaded)."""
        if self._discovered_dim is None:
            self._get_model()
        assert self._discovered_dim is not None
        return self._discovered_dim

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into a contiguous normalized ``(N, dim)`` array."""
        if not texts:
            if self._discovered_dim is not None:
                return np.empty((0, self._discovered_dim), dtype=np.float32)
            if self._embedding_dim_hint is not None:
                return np.empty((0, self._embedding_dim_hint), dtype=np.float32)
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        model = self._get_model()
        expected_dim = self._discovered_dim
        assert expected_dim is not None

        raw_output = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        arr = np.array(raw_output, dtype=np.float32, copy=True)

        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D embedding output, got shape {arr.shape}")
        if arr.shape[0] != len(texts):
            raise ValueError(f"Expected {len(texts)} embedding rows, got {arr.shape[0]}")
        if arr.shape[1] != expected_dim:
            raise ValueError(f"Expected embedding dimension {expected_dim}, got {arr.shape[1]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embedding output must contain only finite values (no NaN or Inf)")

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("Embedding output contains a zero-norm vector")

        normalized = np.ascontiguousarray(arr / norms, dtype=np.float32)
        return normalized

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single non-blank query into a contiguous normalized ``(dim,)`` array."""
        if not query or not query.strip():
            raise ValueError("query must not be empty or whitespace-only")
        return np.ascontiguousarray(self.encode_texts([query])[0], dtype=np.float32)
