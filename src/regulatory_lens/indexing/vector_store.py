"""Pickle-free FAISS ``IndexFlatIP`` vector store with JSON chunk-ID sidecar."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np

from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError

_NORM_TOLERANCE = 1e-3


def _sidecar_path(index_path: Path) -> Path:
    """Return the companion UTF-8 JSON chunk-ID sidecar path for ``index_path``."""
    return Path(f"{index_path}.ids.json")


def _validate_chunk_ids(chunk_ids: Sequence[str], *, context: str) -> list[str]:
    """Copy and validate non-empty, unique string chunk IDs."""
    copied: list[str] = []
    seen: dict[str, int] = {}
    for pos, cid in enumerate(chunk_ids, start=1):
        if not isinstance(cid, str) or not cid.strip():
            raise IndexIntegrityError(
                f"{context}: chunk_id at position {pos} must be a non-empty string"
            )
        if cid in seen:
            raise IndexIntegrityError(
                f"{context}: duplicate chunk_id {cid!r} at position {pos} "
                f"(first seen at position {seen[cid]})"
            )
        seen[cid] = pos
        copied.append(cid)
    return copied


def _validate_finite_and_normalized(vectors_2d: np.ndarray, *, label: str) -> None:
    """Require all vectors to be finite and L2-normalized within tolerance."""
    if not np.all(np.isfinite(vectors_2d)):
        raise ValueError(f"{label} must contain only finite values (no NaN or Inf)")
    norms = np.linalg.norm(vectors_2d, axis=1)
    if np.any(norms == 0.0) or np.any(np.abs(norms - 1.0) > _NORM_TOLERANCE):
        raise ValueError(
            f"{label} must be L2-normalized (unit norm within tolerance {_NORM_TOLERANCE})"
        )


def _create_temp_path(directory: Path, prefix: str, suffix: str) -> Path:
    """Create and immediately close a sibling temporary file path."""
    with tempfile.NamedTemporaryFile(
        dir=directory,
        prefix=prefix,
        suffix=suffix,
        delete=False,
    ) as handle:
        return Path(handle.name)


class VectorStore:
    """Exact cosine-similarity store backed by FAISS ``IndexFlatIP``.

    Document and query vectors must be finite, L2-normalized ``float32`` arrays.
    Positional chunk-ID mappings are persisted alongside the FAISS binary as a
    plain UTF-8 JSON array (``<path>.ids.json``). No ``pickle`` is used.
    """

    def __init__(self, embedding_dim: int) -> None:
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {embedding_dim}")
        self._embedding_dim = int(embedding_dim)
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self._embedding_dim)
        self._chunk_ids: list[str] = []

    @property
    def embedding_dim(self) -> int:
        """Expected embedding vector dimensionality."""
        return self._embedding_dim

    @property
    def ntotal(self) -> int:
        """Number of indexed vectors currently stored."""
        return int(self._index.ntotal)

    def build(self, chunk_ids: Sequence[str], vectors: np.ndarray) -> None:
        """Replace the index contents with aligned ``chunk_ids`` and unit vectors."""
        if not isinstance(vectors, np.ndarray):
            raise ValueError("vectors must be a NumPy ndarray")
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be a 2-D array, got shape {vectors.shape}")
        if vectors.dtype != np.float32:
            raise ValueError(f"vectors must have dtype float32, got {vectors.dtype}")
        if vectors.shape[1] != self._embedding_dim:
            raise ValueError(
                f"vectors dimension {vectors.shape[1]} does not match "
                f"embedding_dim {self._embedding_dim}"
            )
        if len(chunk_ids) != vectors.shape[0]:
            raise IndexIntegrityError(
                f"Vector store length mismatch: {len(chunk_ids)} chunk_ids vs "
                f"{vectors.shape[0]} vectors"
            )

        validated_ids = _validate_chunk_ids(chunk_ids, context="VectorStore.build")

        fresh_index = faiss.IndexFlatIP(self._embedding_dim)
        if vectors.shape[0] > 0:
            _validate_finite_and_normalized(vectors, label="vectors")
            contiguous = np.ascontiguousarray(vectors, dtype=np.float32).copy()
            fresh_index.add(contiguous)

        self._index = fresh_index
        self._chunk_ids = validated_ids

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return up to ``top_k`` ``(chunk_id, cosine_similarity)`` matches.

        Searches all ``ntotal`` exact inner-product scores so equal-score ties
        are broken deterministically by ascending ``chunk_id`` even across the
        ``top_k`` cutoff boundary.
        """
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if not isinstance(query_vector, np.ndarray):
            raise ValueError("query_vector must be a NumPy ndarray")
        if query_vector.ndim != 1:
            raise ValueError(f"query_vector must be a 1-D array, got shape {query_vector.shape}")
        if query_vector.dtype != np.float32:
            raise ValueError(f"query_vector must have dtype float32, got {query_vector.dtype}")
        if query_vector.shape[0] != self._embedding_dim:
            raise ValueError(
                f"query_vector dimension {query_vector.shape[0]} does not match "
                f"embedding_dim {self._embedding_dim}"
            )

        query_2d = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        _validate_finite_and_normalized(query_2d, label="query_vector")

        total = self.ntotal
        if top_k == 0 or total == 0:
            return []

        scores, indices = self._index.search(query_2d, total)
        hits: list[tuple[str, float]] = []
        for raw_idx, raw_score in zip(indices[0], scores[0], strict=True):
            idx = int(raw_idx)
            if 0 <= idx < len(self._chunk_ids):
                hits.append((self._chunk_ids[idx], float(raw_score)))

        hits.sort(key=lambda item: (-item[1], item[0]))
        return hits[:top_k]

    def save(self, path: Path) -> None:
        """Atomically persist the FAISS index and its JSON chunk-ID sidecar."""
        index_path = Path(path)
        ids_path = _sidecar_path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_index: Path | None = None
        tmp_ids: Path | None = None
        try:
            tmp_index = _create_temp_path(index_path.parent, f".{index_path.name}.", ".tmp")
            faiss.write_index(self._index, str(tmp_index))

            tmp_ids = _create_temp_path(ids_path.parent, f".{ids_path.name}.", ".tmp")
            tmp_ids.write_text(
                json.dumps(self._chunk_ids, ensure_ascii=False),
                encoding="utf-8",
            )

            os.replace(tmp_index, index_path)
            tmp_index = None
            os.replace(tmp_ids, ids_path)
            tmp_ids = None
        finally:
            if tmp_index is not None:
                tmp_index.unlink(missing_ok=True)
            if tmp_ids is not None:
                tmp_ids.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> VectorStore:
        """Load and integrity-check a FAISS index and its JSON chunk-ID sidecar."""
        index_path = Path(path)
        ids_path = _sidecar_path(index_path)

        if not index_path.exists():
            raise IndexNotReadyError(f"FAISS index file not found: {index_path}")
        if not ids_path.exists():
            raise IndexNotReadyError(f"FAISS chunk-ID sidecar file not found: {ids_path}")
        if not index_path.is_file():
            raise IndexIntegrityError(f"FAISS index path is not a file: {index_path}")
        if not ids_path.is_file():
            raise IndexIntegrityError(f"FAISS chunk-ID sidecar path is not a file: {ids_path}")

        try:
            raw_ids_text = ids_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise IndexIntegrityError(
                f"FAISS chunk-ID sidecar is not valid UTF-8: {ids_path}"
            ) from exc

        try:
            parsed_ids = json.loads(raw_ids_text)
        except json.JSONDecodeError as exc:
            raise IndexIntegrityError(
                f"FAISS chunk-ID sidecar contains malformed JSON ({exc.msg}): {ids_path}"
            ) from exc

        if not isinstance(parsed_ids, list):
            raise IndexIntegrityError(
                f"FAISS chunk-ID sidecar must contain a JSON array: {ids_path}"
            )
        validated_ids = _validate_chunk_ids(parsed_ids, context=f"Sidecar {ids_path}")

        try:
            index = faiss.read_index(str(index_path))
        except (RuntimeError, ValueError, OSError) as exc:
            raise IndexIntegrityError(
                f"Failed to read FAISS index from {index_path}: {exc}"
            ) from exc

        if not isinstance(index, faiss.IndexFlatIP):
            raise IndexIntegrityError(
                f"Unsupported FAISS index type in {index_path}: expected IndexFlatIP, "
                f"got {type(index).__name__}"
            )
        if index.d < 1:
            raise IndexIntegrityError(f"Invalid FAISS index dimension {index.d} in {index_path}")
        if int(index.ntotal) != len(validated_ids):
            raise IndexIntegrityError(
                f"FAISS index count mismatch for {index_path}: "
                f"index has {int(index.ntotal)} vectors vs {len(validated_ids)} chunk_ids"
            )

        store = cls(embedding_dim=int(index.d))
        store._index = index
        store._chunk_ids = validated_ids
        return store
