"""Offline test-first unit tests for end-to-end index builder and chunk persistence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from regulatory_lens.config import Settings
from regulatory_lens.exceptions import (
    IndexIntegrityError,
    IndexNotReadyError,
    ManifestValidationError,
)
from regulatory_lens.indexing.builder import (
    IndexBuildResult,
    build_index,
    load_chunks,
    save_chunks,
)
from regulatory_lens.indexing.sparse_index import load_bm25_corpus
from regulatory_lens.indexing.vector_store import VectorStore
from regulatory_lens.ingestion.checksum import compute_sha256
from regulatory_lens.models import (
    ChunkRecord,
    DocumentMetadata,
    DocumentStatus,
    IndexManifest,
)


class _FakeEmbedder:
    """Deterministic unit-normalized fake matching the Embedder contract."""

    def __init__(self, dim: int = 4, *, bad_output: np.ndarray | None = None) -> None:
        self._dim = dim
        self._bad_output = bad_output

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self._bad_output is not None:
            return self._bad_output
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        rows = np.zeros((len(texts), self._dim), dtype=np.float32)
        for idx in range(len(texts)):
            rows[idx, idx % self._dim] = 1.0
        return np.ascontiguousarray(rows, dtype=np.float32)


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


def _write_manifest(manifest_path: Path, docs: list[DocumentMetadata]) -> Path:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [doc.model_dump(mode="json") for doc in docs]
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def _make_doc(doc_id: str, file_path: str, sha256: str) -> DocumentMetadata:
    return DocumentMetadata(
        doc_id=doc_id,
        title=f"Synthetic Document {doc_id}",
        document_type="notification",
        status=DocumentStatus.ACTIVE,
        source_url="https://www.rbi.org.in/example",
        file_path=file_path,
        sha256=sha256,
    )


def _make_chunk(idx: int, text: str = "Synthetic regulatory text.") -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"rbi_doc_001::p0001::c{idx:03d}",
        doc_id="rbi_doc_001",
        title="Synthetic Document",
        document_type="notification",
        status=DocumentStatus.ACTIVE,
        page_number=1,
        chunk_index=idx,
        char_start=0,
        char_end=len(text),
        text=text,
    )


# --- A. Chunk persistence ---


def test_save_and_load_chunks_roundtrip_and_empty(tmp_path: Path) -> None:
    chunks = [_make_chunk(0, "First clause."), _make_chunk(1, "Second clause.")]
    chunks_path = tmp_path / "chunks.jsonl"

    save_chunks(chunks_path, chunks)
    loaded = load_chunks(chunks_path)
    assert loaded == chunks
    assert [p.name for p in tmp_path.iterdir()] == ["chunks.jsonl"]

    # Empty chunks round-trip cleanly.
    empty_path = tmp_path / "empty_chunks.jsonl"
    save_chunks(empty_path, [])
    assert load_chunks(empty_path) == []


def test_load_chunks_error_handling(tmp_path: Path) -> None:
    with pytest.raises(IndexNotReadyError):
        load_chunks(tmp_path / "missing.jsonl")

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(IndexIntegrityError, match="line 1"):
        load_chunks(malformed)

    invalid_record = tmp_path / "invalid.jsonl"
    invalid_record.write_text(json.dumps({"doc_id": "rbi_doc_001"}) + "\n", encoding="utf-8")
    with pytest.raises(IndexIntegrityError, match="line 1"):
        load_chunks(invalid_record)

    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(IndexIntegrityError, match="UTF-8"):
        load_chunks(bad_utf8)


# --- B. Successful end-to-end build ---


def test_build_index_creates_aligned_artifacts_and_manifest(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    pdf_one = _create_pdf(
        raw_dir / "rbi_doc_001.pdf",
        [
            "Circular RBI/2023-24/53 covers penal charges in loan accounts clearly.",
            "Short",  # low-text page (< 30 chars)
        ],
    )
    pdf_two = _create_pdf(
        raw_dir / "rbi_doc_002.pdf",
        [
            "Master direction on customer due diligence and KYC compliance rules.",
        ],
    )
    docs = [
        _make_doc("rbi_doc_001", "data/raw/rbi_doc_001.pdf", compute_sha256(pdf_one)),
        _make_doc("rbi_doc_002", "data/raw/rbi_doc_002.pdf", compute_sha256(pdf_two)),
    ]
    manifest_path = _write_manifest(tmp_path / "data" / "corpus_manifest.json", docs)
    index_dir = tmp_path / "data" / "index"
    settings = Settings(project_root=tmp_path, chunk_size=500, chunk_overlap=50, min_page_chars=30)

    result = build_index(
        manifest_path,
        base_dir=tmp_path,
        index_dir=index_dir,
        settings=settings,
        embedder=_FakeEmbedder(dim=4),
    )

    assert isinstance(result, IndexBuildResult)
    assert result.index_dir == index_dir
    for name in (
        "chunks.jsonl",
        "faiss.index",
        "faiss.index.ids.json",
        "bm25_corpus.jsonl",
        "index_manifest.json",
    ):
        assert (index_dir / name).is_file()

    # Exact 1:1 ordering alignment across chunks, FAISS sidecar, and BM25.
    chunks = load_chunks(index_dir / "chunks.jsonl")
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == 2

    bm25_ids, bm25_tokens = load_bm25_corpus(index_dir / "bm25_corpus.jsonl")
    assert bm25_ids == chunk_ids
    assert len(bm25_tokens) == 2

    store = VectorStore.load(index_dir / "faiss.index")
    assert store.embedding_dim == 4
    assert store.ntotal == 2
    sidecar_ids = json.loads((index_dir / "faiss.index.ids.json").read_text(encoding="utf-8"))
    assert sidecar_ids == chunk_ids

    # Manifest fields reflect actual build outputs.
    manifest = IndexManifest.model_validate_json(
        (index_dir / "index_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest == result.manifest
    assert manifest.embedding_model == settings.embedding_model
    assert manifest.embedding_dim == 4
    assert manifest.normalized is True
    assert manifest.chunk_size == 500
    assert manifest.chunk_overlap == 50
    assert manifest.doc_count == 2
    assert manifest.chunk_count == 2
    assert manifest.skipped_low_text_pages == 1
    assert manifest.corpus_manifest_sha256 == compute_sha256(manifest_path)


# --- C. Partial ingestion ---


def test_build_index_non_strict_records_failure_and_indexes_valid_doc(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    good_pdf = _create_pdf(
        raw_dir / "rbi_good.pdf",
        ["Valid readable regulatory document page for partial ingestion."],
    )
    corrupt_pdf = raw_dir / "rbi_corrupt.pdf"
    corrupt_pdf.write_bytes(b"corrupt non-pdf bytes")

    docs = [
        _make_doc("rbi_good", "data/raw/rbi_good.pdf", compute_sha256(good_pdf)),
        _make_doc("rbi_corrupt", "data/raw/rbi_corrupt.pdf", compute_sha256(corrupt_pdf)),
    ]
    manifest_path = _write_manifest(tmp_path / "corpus_manifest.json", docs)
    index_dir = tmp_path / "index"

    result = build_index(
        manifest_path,
        base_dir=tmp_path,
        index_dir=index_dir,
        embedder=_FakeEmbedder(dim=4),
        strict=False,
    )

    assert result.ingestion.documents_total == 2
    assert result.ingestion.documents_succeeded == 1
    assert result.ingestion.documents_failed == 1
    assert len(result.ingestion.failures) == 1
    assert result.ingestion.failures[0].doc_id == "rbi_corrupt"
    assert result.manifest.doc_count == 1
    assert result.manifest.chunk_count == 1


# --- D. Strict mode ---


def test_build_index_strict_checksum_mismatch_writes_no_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    bad_pdf = _create_pdf(raw_dir / "rbi_bad.pdf", ["PDF with wrong checksum in manifest."])
    docs = [_make_doc("rbi_bad", "data/raw/rbi_bad.pdf", "0" * 64)]
    manifest_path = _write_manifest(tmp_path / "corpus_manifest.json", docs)
    index_dir = tmp_path / "index"

    assert bad_pdf.exists()
    with pytest.raises(ManifestValidationError, match="rbi_bad"):
        build_index(
            manifest_path,
            base_dir=tmp_path,
            index_dir=index_dir,
            embedder=_FakeEmbedder(dim=4),
            strict=True,
        )

    assert not index_dir.exists() or list(index_dir.iterdir()) == []


# --- E. Empty corpus ---


def test_build_index_empty_corpus_produces_consistent_artifacts(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "empty_manifest.json", [])
    index_dir = tmp_path / "index"

    result = build_index(
        manifest_path,
        base_dir=tmp_path,
        index_dir=index_dir,
        embedder=_FakeEmbedder(dim=6),
    )

    assert result.manifest.doc_count == 0
    assert result.manifest.chunk_count == 0
    assert result.manifest.embedding_dim == 6
    assert result.manifest.skipped_low_text_pages == 0
    assert load_chunks(index_dir / "chunks.jsonl") == []
    assert load_bm25_corpus(index_dir / "bm25_corpus.jsonl") == ([], [])
    store = VectorStore.load(index_dir / "faiss.index")
    assert store.embedding_dim == 6
    assert store.ntotal == 0


# --- F. Failure handling ---


def test_build_index_missing_or_malformed_manifest_fails_before_writing(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"

    with pytest.raises(FileNotFoundError):
        build_index(
            tmp_path / "missing.json",
            base_dir=tmp_path,
            index_dir=index_dir,
            embedder=_FakeEmbedder(dim=4),
        )
    assert not index_dir.exists()

    malformed = tmp_path / "bad_manifest.json"
    malformed.write_text("{not an array", encoding="utf-8")
    with pytest.raises(ManifestValidationError):
        build_index(
            malformed,
            base_dir=tmp_path,
            index_dir=index_dir,
            embedder=_FakeEmbedder(dim=4),
        )
    assert not index_dir.exists()


def test_build_index_invalid_embedding_output_raises(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    pdf = _create_pdf(
        raw_dir / "rbi_doc_001.pdf",
        ["Valid document page whose fake embedding is malformed."],
    )
    docs = [_make_doc("rbi_doc_001", "data/raw/rbi_doc_001.pdf", compute_sha256(pdf))]
    manifest_path = _write_manifest(tmp_path / "manifest.json", docs)
    index_dir = tmp_path / "index"

    bad_embedder = _FakeEmbedder(dim=4, bad_output=np.asarray([[2.0, 0.0, 0.0, 0.0]], np.float32))
    with pytest.raises(ValueError, match="normalized"):
        build_index(
            manifest_path,
            base_dir=tmp_path,
            index_dir=index_dir,
            embedder=bad_embedder,
        )
