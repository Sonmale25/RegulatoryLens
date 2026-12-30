"""Offline test-first unit tests for ``HybridRetriever`` loading and search."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from regulatory_lens.config import Settings
from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError
from regulatory_lens.indexing.builder import build_index
from regulatory_lens.ingestion.checksum import compute_sha256
from regulatory_lens.models import (
    DocumentMetadata,
    DocumentStatus,
    RetrievalHit,
    RetrievalMode,
)
from regulatory_lens.retrieval.retriever import HybridRetriever


class _FakeEmbedder:
    """Deterministic orthogonal/keyword-driven fake embedder (no HF/network)."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.query_calls: list[str] = []

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def _vector_for_text(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.zeros(self._dim, dtype=np.float32)
        if "kyc" in lower or "due diligence" in lower:
            vec[0] = 1.0
        elif "penal" in lower or "loan" in lower:
            vec[1] = 1.0
        elif "payment" in lower or "security" in lower:
            vec[2] = 1.0
        else:
            vec[3] = 1.0
        return vec

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        return np.ascontiguousarray(
            np.vstack([self._vector_for_text(t) for t in texts]),
            dtype=np.float32,
        )

    def encode_query(self, query: str) -> np.ndarray:
        self.query_calls.append(query)
        return np.ascontiguousarray(self._vector_for_text(query), dtype=np.float32)


def _create_pdf(pdf_path: Path, pages: list[str]) -> Path:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text(pymupdf.Point(72, 72), text, fontsize=11)
        doc.save(str(pdf_path))
    finally:
        doc.close()
    return pdf_path


def _build_synthetic_index(
    tmp_path: Path,
    texts: list[tuple[str, str]],
    *,
    embedder: _FakeEmbedder | None = None,
) -> tuple[Path, _FakeEmbedder]:
    raw_dir = tmp_path / "data" / "raw"
    docs: list[DocumentMetadata] = []
    for doc_id, body in texts:
        pdf_path = _create_pdf(raw_dir / f"{doc_id}.pdf", [body])
        docs.append(
            DocumentMetadata(
                doc_id=doc_id,
                title=f"Synthetic {doc_id}",
                document_type="notification",
                status=DocumentStatus.ACTIVE,
                source_url="https://www.rbi.org.in/example",
                file_path=f"data/raw/{doc_id}.pdf",
                sha256=compute_sha256(pdf_path),
            )
        )

    manifest_path = tmp_path / "data" / "corpus_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps([doc.model_dump(mode="json") for doc in docs], indent=2),
        encoding="utf-8",
    )
    index_dir = tmp_path / "data" / "index"
    active_embedder = embedder or _FakeEmbedder(dim=4)
    settings = Settings(project_root=tmp_path, chunk_size=500, chunk_overlap=50, min_page_chars=10)
    build_index(
        manifest_path,
        base_dir=tmp_path,
        index_dir=index_dir,
        settings=settings,
        embedder=active_embedder,
    )
    return index_dir, active_embedder


_CORPUS = [
    ("rbi_doc_001", "Customer due diligence and KYC compliance verification rules."),
    ("rbi_doc_002", "Circular RBI/2023-24/53 covers penal charges in loan accounts."),
    ("rbi_doc_003", "Master direction on digital payment security controls framework."),
    ("rbi_doc_004", "General board oversight and annual governance policy requirements."),
]


# --- A & C/D/E. Loading and retrieval modes ---


def test_retriever_dense_bm25_and_hybrid_modes(tmp_path: Path) -> None:
    index_dir, embedder = _build_synthetic_index(tmp_path, _CORPUS)
    retriever = HybridRetriever.from_index_dir(index_dir, embedder=embedder)

    # Dense retrieval populates dense_* and final_rank, leaving bm25_*/rrf_* None.
    dense_hits = retriever.retrieve("kyc rules", mode=RetrievalMode.DENSE, top_k=2, candidate_k=4)
    assert len(dense_hits) == 2
    assert all(isinstance(h, RetrievalHit) for h in dense_hits)
    assert dense_hits[0].chunk.doc_id == "rbi_doc_001"
    assert dense_hits[0].dense_rank == 1
    assert dense_hits[0].dense_score == pytest.approx(1.0, abs=1e-5)
    assert dense_hits[0].final_rank == 1
    assert dense_hits[0].bm25_rank is None
    assert dense_hits[0].bm25_score is None
    assert dense_hits[0].rrf_score is None

    # BM25 retrieval populates bm25_* and final_rank, leaving dense_*/rrf_* None.
    bm25_hits = retriever.retrieve(
        "RBI/2023-24/53", mode=RetrievalMode.BM25, top_k=2, candidate_k=4
    )
    assert len(bm25_hits) == 1
    assert bm25_hits[0].chunk.doc_id == "rbi_doc_002"
    assert bm25_hits[0].bm25_rank == 1
    assert bm25_hits[0].bm25_score is not None and bm25_hits[0].bm25_score > 0.0
    assert bm25_hits[0].final_rank == 1
    assert bm25_hits[0].dense_rank is None
    assert bm25_hits[0].dense_score is None
    assert bm25_hits[0].rrf_score is None

    # Hybrid retrieval fuses via RRF, preserving both retriever scores/ranks.
    hybrid_hits = retriever.retrieve(
        "kyc due diligence", mode=RetrievalMode.HYBRID, top_k=2, candidate_k=4, rrf_k=60
    )
    assert len(hybrid_hits) == 2
    top = hybrid_hits[0]
    assert top.chunk.doc_id == "rbi_doc_001"
    assert top.dense_rank == 1
    assert top.bm25_rank == 1
    assert top.dense_score is not None
    assert top.bm25_score is not None
    assert top.rrf_score == pytest.approx((1.0 / 61) + (1.0 / 61))
    assert top.final_rank == 1


def test_retriever_hybrid_handles_disjoint_and_partial_candidates(tmp_path: Path) -> None:
    index_dir, embedder = _build_synthetic_index(tmp_path, _CORPUS)
    retriever = HybridRetriever.from_index_dir(index_dir, embedder=embedder)

    # 'nonexistentxyz' hits no BM25 tokens; fake embedder maps it to dim 3 (rbi_doc_004).
    partial_hits = retriever.retrieve(
        "nonexistentxyz", mode=RetrievalMode.HYBRID, top_k=2, candidate_k=4
    )
    assert len(partial_hits) == 2
    assert partial_hits[0].chunk.doc_id == "rbi_doc_004"
    assert partial_hits[0].dense_rank == 1
    assert partial_hits[0].bm25_rank is None
    assert partial_hits[0].rrf_score == pytest.approx(1.0 / 61)


# --- B. Load-time integrity ---


def test_retriever_load_missing_and_malformed_artifacts(tmp_path: Path) -> None:
    with pytest.raises(IndexNotReadyError):
        HybridRetriever.from_index_dir(tmp_path / "absent", embedder=_FakeEmbedder(dim=4))

    index_dir, embedder = _build_synthetic_index(tmp_path, _CORPUS)
    (index_dir / "index_manifest.json").write_text("{malformed", encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        HybridRetriever.from_index_dir(index_dir, embedder=embedder)

    # Missing required artifact raises IndexNotReadyError.
    tmp_missing = tmp_path / "missing_artifact"
    missing_dir, emb2 = _build_synthetic_index(tmp_missing, _CORPUS)
    (missing_dir / "bm25_corpus.jsonl").unlink()
    with pytest.raises(IndexNotReadyError):
        HybridRetriever.from_index_dir(missing_dir, embedder=emb2)


def test_retriever_load_rejects_mismatched_manifest_sidecar_and_bm25(tmp_path: Path) -> None:
    # 1. Manifest chunk_count mismatch
    dir_count, emb_count = _build_synthetic_index(tmp_path / "count", _CORPUS)
    manifest_path = dir_count / "index_manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["chunk_count"] = 999
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        HybridRetriever.from_index_dir(dir_count, embedder=emb_count)

    # 2. Manifest embedding_dim mismatch vs FAISS
    dir_dim, emb_dim = _build_synthetic_index(tmp_path / "dim", _CORPUS)
    dim_manifest = dir_dim / "index_manifest.json"
    dim_data = json.loads(dim_manifest.read_text(encoding="utf-8"))
    dim_data["embedding_dim"] = 8
    dim_manifest.write_text(json.dumps(dim_data), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        HybridRetriever.from_index_dir(dir_dim, embedder=emb_dim)

    # 3. FAISS sidecar ordering mismatch
    dir_sidecar, emb_sidecar = _build_synthetic_index(tmp_path / "sidecar", _CORPUS)
    sidecar_path = dir_sidecar / "faiss.index.ids.json"
    sidecar_ids = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar_ids[0], sidecar_ids[1] = sidecar_ids[1], sidecar_ids[0]
    sidecar_path.write_text(json.dumps(sidecar_ids), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        HybridRetriever.from_index_dir(dir_sidecar, embedder=emb_sidecar)

    # 4. BM25 ordering mismatch
    dir_bm25, emb_bm25 = _build_synthetic_index(tmp_path / "bm25", _CORPUS)
    bm25_path = dir_bm25 / "bm25_corpus.jsonl"
    bm25_lines = bm25_path.read_text(encoding="utf-8").splitlines()
    bm25_lines[0], bm25_lines[1] = bm25_lines[1], bm25_lines[0]
    bm25_path.write_text("\n".join(bm25_lines) + "\n", encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        HybridRetriever.from_index_dir(dir_bm25, embedder=emb_bm25)


# --- F. Validation and edge cases ---


def test_retriever_validation_and_zero_cost_empty_paths(tmp_path: Path) -> None:
    index_dir, embedder = _build_synthetic_index(tmp_path, _CORPUS)
    retriever = HybridRetriever.from_index_dir(index_dir, embedder=embedder)

    with pytest.raises(ValueError):
        retriever.retrieve("kyc", top_k=-1, candidate_k=5)
    with pytest.raises(ValueError):
        retriever.retrieve("kyc", top_k=1, candidate_k=-1)
    with pytest.raises(ValueError):
        retriever.retrieve("kyc", top_k=1, candidate_k=5, rrf_k=-1)
    with pytest.raises(ValueError):
        retriever.retrieve("kyc", top_k=5, candidate_k=2)
    with pytest.raises(ValueError):
        retriever.retrieve("kyc", mode=RetrievalMode.HYBRID_RERANK, top_k=2, candidate_k=5)

    # Empty/whitespace query and top_k=0 must return [] without calling embedder.
    embedder.query_calls.clear()
    assert retriever.retrieve("", mode=RetrievalMode.HYBRID, top_k=2, candidate_k=4) == []
    assert retriever.retrieve("   \t\n ", mode=RetrievalMode.DENSE, top_k=2, candidate_k=4) == []
    assert retriever.retrieve("kyc", mode=RetrievalMode.HYBRID, top_k=0, candidate_k=4) == []
    assert embedder.query_calls == []


def test_retriever_empty_index_returns_empty_without_embedding(tmp_path: Path) -> None:
    index_dir, embedder = _build_synthetic_index(tmp_path, [])
    retriever = HybridRetriever.from_index_dir(index_dir, embedder=embedder)

    embedder.query_calls.clear()
    assert retriever.retrieve("kyc", mode=RetrievalMode.DENSE, top_k=3, candidate_k=5) == []
    assert retriever.retrieve("kyc", mode=RetrievalMode.BM25, top_k=3, candidate_k=5) == []
    assert retriever.retrieve("kyc", mode=RetrievalMode.HYBRID, top_k=3, candidate_k=5) == []
    assert embedder.query_calls == []
