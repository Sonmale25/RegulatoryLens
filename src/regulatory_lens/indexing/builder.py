"""End-to-end index builder coordinating ingestion, chunking, and artifact persistence."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from regulatory_lens.config import Settings
from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError
from regulatory_lens.indexing.embedder import Embedder
from regulatory_lens.indexing.sparse_index import load_bm25_corpus, save_bm25_corpus
from regulatory_lens.indexing.vector_store import VectorStore
from regulatory_lens.ingestion.batch import BatchIngestionResult, ingest_documents
from regulatory_lens.ingestion.checksum import compute_sha256
from regulatory_lens.ingestion.chunker import chunk_document
from regulatory_lens.ingestion.manifest import load_manifest
from regulatory_lens.models import ChunkRecord, IndexManifest

CHUNKS_FILENAME = "chunks.jsonl"
FAISS_INDEX_FILENAME = "faiss.index"
FAISS_IDS_FILENAME = "faiss.index.ids.json"
BM25_CORPUS_FILENAME = "bm25_corpus.jsonl"
INDEX_MANIFEST_FILENAME = "index_manifest.json"


class EmbedderProtocol(Protocol):
    """Minimal embedder interface required by ``build_index``."""

    @property
    def embedding_dim(self) -> int: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class IndexBuildResult(BaseModel):
    """Summary returned after building and validating local index artifacts."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    manifest: IndexManifest
    ingestion: BatchIngestionResult
    index_dir: Path
    artifacts: dict[str, Path]


def _write_text_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text via a sibling temp file and atomic ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
            newline="\n",
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def save_chunks(path: Path, chunks: Sequence[ChunkRecord]) -> None:
    """Persist ordered ``ChunkRecord`` entries as UTF-8 JSONL atomically."""
    lines = [chunk.model_dump_json() for chunk in chunks]
    content = "\n".join(lines) + ("\n" if lines else "")
    _write_text_atomic(path, content)


def load_chunks(path: Path) -> list[ChunkRecord]:
    """Load and validate ordered ``ChunkRecord`` entries from UTF-8 JSONL.

    An empty file returns ``[]``.

    Raises:
        IndexNotReadyError: If ``path`` does not exist.
        IndexIntegrityError: If the file is not a regular file, is invalid UTF-8,
            contains malformed JSON, fails ``ChunkRecord`` validation, or has
            duplicate ``chunk_id`` values.
    """
    target = Path(path)
    if not target.exists():
        raise IndexNotReadyError(f"Chunks file not found: {target}")
    if not target.is_file():
        raise IndexIntegrityError(f"Chunks path is not a file: {target}")

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise IndexIntegrityError(f"Chunks file {target} is not valid UTF-8") from exc

    records: list[ChunkRecord] = []
    seen_ids: dict[str, int] = {}

    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise IndexIntegrityError(
                f"Chunks file {target} line {line_no}: malformed JSON ({exc.msg})"
            ) from exc

        if not isinstance(payload, dict):
            raise IndexIntegrityError(
                f"Chunks file {target} line {line_no}: expected a JSON object, "
                f"got {type(payload).__name__}"
            )

        try:
            record = ChunkRecord.model_validate(payload)
        except ValidationError as exc:
            raise IndexIntegrityError(
                f"Chunks file {target} line {line_no}: invalid ChunkRecord: {exc}"
            ) from exc

        if record.chunk_id in seen_ids:
            first_line = seen_ids[record.chunk_id]
            raise IndexIntegrityError(
                f"Chunks file {target} line {line_no}: duplicate chunk_id {record.chunk_id!r} "
                f"(first defined on line {first_line})"
            )

        seen_ids[record.chunk_id] = line_no
        records.append(record)

    return records


def _verify_written_alignment(
    chunks_path: Path,
    faiss_path: Path,
    faiss_ids_path: Path,
    bm25_path: Path,
    expected_ids: list[str],
    expected_dim: int,
) -> None:
    """Confirm all persisted artifacts align 1:1 before writing index_manifest.json."""
    loaded_chunks = load_chunks(chunks_path)
    loaded_chunk_ids = [chunk.chunk_id for chunk in loaded_chunks]
    if loaded_chunk_ids != expected_ids:
        raise IndexIntegrityError(
            f"Alignment mismatch in {chunks_path}: persisted chunk IDs differ from build output"
        )

    bm25_ids, _ = load_bm25_corpus(bm25_path)
    if bm25_ids != expected_ids:
        raise IndexIntegrityError(
            f"Alignment mismatch in {bm25_path}: BM25 chunk IDs differ from chunks.jsonl"
        )

    loaded_store = VectorStore.load(faiss_path)
    if loaded_store.embedding_dim != expected_dim:
        raise IndexIntegrityError(
            f"FAISS dimension mismatch in {faiss_path}: "
            f"expected {expected_dim}, got {loaded_store.embedding_dim}"
        )
    if loaded_store.ntotal != len(expected_ids):
        raise IndexIntegrityError(
            f"FAISS vector count mismatch in {faiss_path}: "
            f"expected {len(expected_ids)}, got {loaded_store.ntotal}"
        )

    sidecar_ids = json.loads(faiss_ids_path.read_text(encoding="utf-8"))
    if sidecar_ids != expected_ids:
        raise IndexIntegrityError(
            f"Alignment mismatch in {faiss_ids_path}: sidecar IDs differ from chunks.jsonl"
        )


def build_index(
    manifest_path: Path,
    base_dir: Path,
    index_dir: Path,
    *,
    settings: Settings | None = None,
    embedder: EmbedderProtocol | None = None,
    strict: bool = False,
) -> IndexBuildResult:
    """Run ingestion, chunking, embedding, indexing, and manifest creation end to end.

    Writes ``index_manifest.json`` **last** after verifying 1:1 alignment across
    ``chunks.jsonl``, ``faiss.index``, ``faiss.index.ids.json``, and
    ``bm25_corpus.jsonl``.
    """
    manifest_file = Path(manifest_path)
    corpus_docs = load_manifest(manifest_file)
    corpus_manifest_sha256 = compute_sha256(manifest_file)

    cfg = settings if settings is not None else Settings()
    ingestion = ingest_documents(
        corpus_docs,
        base_dir=Path(base_dir),
        min_page_chars=cfg.min_page_chars,
        strict=strict,
    )

    chunks: list[ChunkRecord] = []
    for ingested_doc in ingestion.documents:
        chunks.extend(
            chunk_document(
                ingested_doc.metadata,
                ingested_doc.pages,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
        )

    active_embedder: EmbedderProtocol = (
        embedder
        if embedder is not None
        else Embedder(
            model_name=cfg.embedding_model,
            device="cpu",
            cache_folder=cfg.hf_home,
        )
    )

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if chunks:
        vectors = active_embedder.encode_texts([chunk.text for chunk in chunks])
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(
                f"Expected 2-D embedding matrix with {len(chunks)} rows, got shape {vectors.shape}"
            )
        embedding_dim = int(vectors.shape[1])
    else:
        embedding_dim = int(active_embedder.embedding_dim)
        vectors = np.empty((0, embedding_dim), dtype=np.float32)

    # Validate vectors and build FAISS index in memory before writing any artifacts.
    store = VectorStore(embedding_dim=embedding_dim)
    store.build(chunk_ids, vectors)

    target_dir = Path(index_dir)
    chunks_path = target_dir / CHUNKS_FILENAME
    faiss_path = target_dir / FAISS_INDEX_FILENAME
    faiss_ids_path = target_dir / FAISS_IDS_FILENAME
    bm25_path = target_dir / BM25_CORPUS_FILENAME
    index_manifest_path = target_dir / INDEX_MANIFEST_FILENAME

    save_chunks(chunks_path, chunks)
    store.save(faiss_path)
    save_bm25_corpus(bm25_path, chunks)

    _verify_written_alignment(
        chunks_path=chunks_path,
        faiss_path=faiss_path,
        faiss_ids_path=faiss_ids_path,
        bm25_path=bm25_path,
        expected_ids=chunk_ids,
        expected_dim=embedding_dim,
    )

    manifest = IndexManifest(
        built_at=datetime.now(UTC),
        embedding_model=cfg.embedding_model,
        embedding_dim=embedding_dim,
        normalized=True,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        doc_count=ingestion.documents_succeeded,
        chunk_count=len(chunks),
        skipped_low_text_pages=ingestion.low_text_page_count,
        corpus_manifest_sha256=corpus_manifest_sha256,
    )
    _write_text_atomic(index_manifest_path, manifest.model_dump_json(indent=2) + "\n")

    return IndexBuildResult(
        manifest=manifest,
        ingestion=ingestion,
        index_dir=target_dir,
        artifacts={
            "chunks": chunks_path,
            "faiss_index": faiss_path,
            "faiss_ids": faiss_ids_path,
            "bm25_corpus": bm25_path,
            "index_manifest": index_manifest_path,
        },
    )
