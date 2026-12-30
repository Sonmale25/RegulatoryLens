"""Unified Dense, BM25, and Hybrid (RRF) retriever with load-time integrity checks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import ValidationError

from regulatory_lens.config import Settings
from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError
from regulatory_lens.indexing.builder import (
    BM25_CORPUS_FILENAME,
    CHUNKS_FILENAME,
    FAISS_IDS_FILENAME,
    FAISS_INDEX_FILENAME,
    INDEX_MANIFEST_FILENAME,
    load_chunks,
)
from regulatory_lens.indexing.embedder import Embedder
from regulatory_lens.indexing.sparse_index import SparseIndex, load_bm25_corpus
from regulatory_lens.indexing.vector_store import VectorStore
from regulatory_lens.models import ChunkRecord, IndexManifest, RetrievalHit, RetrievalMode
from regulatory_lens.retrieval.rrf import reciprocal_rank_fusion


class QueryEmbedderProtocol(Protocol):
    """Minimal query embedder interface required by ``HybridRetriever``."""

    @property
    def embedding_dim(self) -> int: ...

    def encode_query(self, query: str) -> np.ndarray: ...


def _load_index_manifest(path: Path) -> IndexManifest:
    """Load and validate ``index_manifest.json``."""
    target = Path(path)
    if not target.exists():
        raise IndexNotReadyError(f"Index manifest file not found: {target}")
    if not target.is_file():
        raise IndexIntegrityError(f"Index manifest path is not a file: {target}")

    try:
        raw_text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise IndexIntegrityError(f"Index manifest {target} is not valid UTF-8") from exc

    try:
        return IndexManifest.model_validate_json(raw_text)
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        raise IndexIntegrityError(f"Invalid index manifest in {target}: {exc}") from exc


def _load_sidecar_ids(path: Path) -> list[str]:
    """Read raw ordered chunk IDs from ``faiss.index.ids.json`` for alignment checks."""
    if not path.exists():
        raise IndexNotReadyError(f"FAISS chunk-ID sidecar file not found: {path}")
    if not path.is_file():
        raise IndexIntegrityError(f"FAISS chunk-ID sidecar path is not a file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexIntegrityError(f"Invalid FAISS chunk-ID sidecar {path}: {exc}") from exc
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise IndexIntegrityError(f"FAISS chunk-ID sidecar {path} must be a JSON list of strings")
    return data


class HybridRetriever:
    """Retriever supporting ``dense``, ``bm25``, and ``hybrid`` (RRF) modes.

    Loads and validates all local index artifacts before serving queries and
    delegates hybrid fusion to ``reciprocal_rank_fusion()``.
    """

    def __init__(
        self,
        manifest: IndexManifest,
        chunks: Sequence[ChunkRecord],
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        embedder: QueryEmbedderProtocol,
    ) -> None:
        self._manifest = manifest
        self._chunks: list[ChunkRecord] = list(chunks)
        self._chunks_by_id: dict[str, ChunkRecord] = {
            chunk.chunk_id: chunk for chunk in self._chunks
        }
        self._vector_store = vector_store
        self._sparse_index = sparse_index
        self._embedder = embedder

    @property
    def manifest(self) -> IndexManifest:
        """Loaded ``IndexManifest`` for the active index snapshot."""
        return self._manifest

    @property
    def chunk_count(self) -> int:
        """Number of indexed chunks currently loaded."""
        return len(self._chunks)

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path,
        *,
        embedder: QueryEmbedderProtocol | None = None,
        settings: Settings | None = None,
    ) -> HybridRetriever:
        """Load and integrity-check all index artifacts from ``index_dir``."""
        target_dir = Path(index_dir)
        manifest_path = target_dir / INDEX_MANIFEST_FILENAME
        chunks_path = target_dir / CHUNKS_FILENAME
        faiss_path = target_dir / FAISS_INDEX_FILENAME
        faiss_ids_path = target_dir / FAISS_IDS_FILENAME
        bm25_path = target_dir / BM25_CORPUS_FILENAME

        manifest = _load_index_manifest(manifest_path)
        chunks = load_chunks(chunks_path)
        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunks) != manifest.chunk_count:
            raise IndexIntegrityError(
                f"Chunk count mismatch: chunks.jsonl has {len(chunks)}, "
                f"index_manifest.json expects {manifest.chunk_count}"
            )

        vector_store = VectorStore.load(faiss_path)
        if vector_store.embedding_dim != manifest.embedding_dim:
            raise IndexIntegrityError(
                f"Embedding dimension mismatch: FAISS index has {vector_store.embedding_dim}, "
                f"index_manifest.json expects {manifest.embedding_dim}"
            )
        if vector_store.ntotal != len(chunks):
            raise IndexIntegrityError(
                f"FAISS vector count mismatch: index has {vector_store.ntotal}, "
                f"chunks.jsonl has {len(chunks)}"
            )

        sidecar_ids = _load_sidecar_ids(faiss_ids_path)
        if sidecar_ids != chunk_ids:
            raise IndexIntegrityError(
                f"FAISS sidecar ID alignment mismatch in {faiss_ids_path} vs {chunks_path}"
            )

        bm25_ids, bm25_tokens = load_bm25_corpus(bm25_path)
        if bm25_ids != chunk_ids:
            raise IndexIntegrityError(
                f"BM25 chunk ID alignment mismatch in {bm25_path} vs {chunks_path}"
            )
        sparse_index = SparseIndex(bm25_ids, bm25_tokens)

        cfg = settings if settings is not None else Settings()
        active_embedder: QueryEmbedderProtocol = (
            embedder
            if embedder is not None
            else Embedder(
                model_name=manifest.embedding_model,
                device="cpu",
                embedding_dim=manifest.embedding_dim,
                cache_folder=cfg.hf_home,
            )
        )

        return cls(
            manifest=manifest,
            chunks=chunks,
            vector_store=vector_store,
            sparse_index=sparse_index,
            embedder=active_embedder,
        )

    def _resolve_chunk(self, chunk_id: str) -> ChunkRecord:
        chunk = self._chunks_by_id.get(chunk_id)
        if chunk is None:
            raise IndexIntegrityError(
                f"Retriever returned unknown chunk_id {chunk_id!r} absent from chunks.jsonl"
            )
        return chunk

    def _search_dense(self, query: str, limit: int) -> list[RetrievalHit]:
        query_vector = self._embedder.encode_query(query)
        raw_hits = self._vector_store.search(query_vector, limit)
        return [
            RetrievalHit(
                chunk=self._resolve_chunk(chunk_id),
                dense_rank=rank,
                dense_score=score,
                final_rank=rank,
            )
            for rank, (chunk_id, score) in enumerate(raw_hits, start=1)
        ]

    def _search_bm25(self, query: str, limit: int) -> list[RetrievalHit]:
        raw_hits = self._sparse_index.search(query, limit)
        return [
            RetrievalHit(
                chunk=self._resolve_chunk(chunk_id),
                bm25_rank=rank,
                bm25_score=score,
                final_rank=rank,
            )
            for rank, (chunk_id, score) in enumerate(raw_hits, start=1)
        ]

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]:
        """Retrieve ranked ``RetrievalHit`` results in ``dense``, ``bm25``, or ``hybrid`` mode."""
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if candidate_k < 0:
            raise ValueError(f"candidate_k must be >= 0, got {candidate_k}")
        if rrf_k < 0:
            raise ValueError(f"rrf_k must be >= 0, got {rrf_k}")
        if candidate_k < top_k:
            raise ValueError(
                f"candidate_k ({candidate_k}) must be greater than or equal to top_k ({top_k})"
            )
        if mode is RetrievalMode.HYBRID_RERANK:
            raise ValueError(
                "RetrievalMode.HYBRID_RERANK is not supported directly by HybridRetriever"
            )

        if not query or not query.strip() or top_k == 0 or not self._chunks:
            return []

        if mode is RetrievalMode.DENSE:
            return self._search_dense(query, top_k)
        if mode is RetrievalMode.BM25:
            return self._search_bm25(query, top_k)
        if mode is RetrievalMode.HYBRID:
            dense_hits = self._search_dense(query, candidate_k)
            bm25_hits = self._search_bm25(query, candidate_k)
            fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=rrf_k)
            return fused[:top_k]

        raise ValueError(f"Unsupported retrieval mode: {mode!r}")
