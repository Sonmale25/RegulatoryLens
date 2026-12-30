"""Offline test-first unit tests for JSONL BM25 sparse corpus persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError
from regulatory_lens.indexing.sparse_index import load_bm25_corpus, save_bm25_corpus
from regulatory_lens.models import ChunkRecord, DocumentStatus


def _make_chunk(idx: int, text: str, doc_id: str = "rbi_doc_001", page: int = 1) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{doc_id}::p{page:04d}::c{idx:03d}",
        doc_id=doc_id,
        title="Synthetic Test Document",
        document_type="notification",
        status=DocumentStatus.PENDING_VERIFICATION,
        page_number=page,
        chunk_index=idx,
        char_start=0,
        char_end=len(text),
        text=text,
    )


def test_save_and_load_bm25_corpus_roundtrip_and_plain_jsonl(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(0, "Circular RBI/2023-24/53 applies to KYC."),
        _make_chunk(1, "Section 45-IA NBFC rate 4.5% on 2025-05-08."),
    ]
    corpus_path = tmp_path / "bm25_corpus.jsonl"

    save_bm25_corpus(corpus_path, chunks)

    # Confirm plain UTF-8 JSONL (not pickle) and exact object schema.
    raw_lines = corpus_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    assert json.loads(raw_lines[0]) == {
        "chunk_id": "rbi_doc_001::p0001::c000",
        "tokens": ["circular", "rbi/2023-24/53", "applies", "to", "kyc"],
    }

    chunk_ids, token_lists = load_bm25_corpus(corpus_path)
    assert chunk_ids == [
        "rbi_doc_001::p0001::c000",
        "rbi_doc_001::p0001::c001",
    ]
    assert token_lists == [
        ["circular", "rbi/2023-24/53", "applies", "to", "kyc"],
        ["section", "45-ia", "nbfc", "rate", "4.5", "on", "2025-05-08"],
    ]
    # No leftover temporary files in output directory.
    assert [p.name for p in tmp_path.iterdir()] == ["bm25_corpus.jsonl"]


def test_save_and_load_empty_bm25_corpus(tmp_path: Path) -> None:
    corpus_path = tmp_path / "bm25_corpus.jsonl"
    save_bm25_corpus(corpus_path, [])

    chunk_ids, token_lists = load_bm25_corpus(corpus_path)
    assert chunk_ids == []
    assert token_lists == []


def test_punctuation_only_chunk_persists_empty_token_list(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(0, "First valid passage."),
        _make_chunk(1, "... --- /// !?"),
        _make_chunk(2, "Third valid passage."),
    ]
    corpus_path = tmp_path / "bm25_corpus.jsonl"
    save_bm25_corpus(corpus_path, chunks)

    chunk_ids, token_lists = load_bm25_corpus(corpus_path)
    assert chunk_ids == [c.chunk_id for c in chunks]
    assert token_lists[1] == []
    assert len(token_lists) == 3


def test_load_bm25_corpus_missing_file_raises_index_not_ready(tmp_path: Path) -> None:
    missing = tmp_path / "missing_bm25.jsonl"
    with pytest.raises(IndexNotReadyError, match="missing_bm25.jsonl"):
        load_bm25_corpus(missing)


@pytest.mark.parametrize(
    ("lines", "expected_match"),
    [
        (["{not valid json"], r"(?s)bad\.jsonl.*line 1"),
        ([json.dumps(["a", "list"])], r"(?s)bad\.jsonl.*line 1"),
        ([json.dumps({"chunk_id": "rbi_doc_001::p0001::c000"})], r"(?s)bad\.jsonl.*line 1"),
        ([json.dumps({"tokens": ["kyc"]})], r"(?s)bad\.jsonl.*line 1"),
        (
            [json.dumps({"chunk_id": "", "tokens": ["kyc"]})],
            r"(?s)bad\.jsonl.*line 1",
        ),
        (
            [json.dumps({"chunk_id": 123, "tokens": ["kyc"]})],
            r"(?s)bad\.jsonl.*line 1",
        ),
        (
            [json.dumps({"chunk_id": "rbi_doc_001::p0001::c000", "tokens": [123]})],
            r"(?s)bad\.jsonl.*line 1",
        ),
        (
            [json.dumps({"chunk_id": "rbi_doc_001::p0001::c000", "tokens": "kyc"})],
            r"(?s)bad\.jsonl.*line 1",
        ),
    ],
)
def test_load_bm25_corpus_invalid_records_raise_integrity_error(
    tmp_path: Path,
    lines: list[str],
    expected_match: str,
) -> None:
    corpus_path = tmp_path / "bad.jsonl"
    corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(IndexIntegrityError, match=expected_match):
        load_bm25_corpus(corpus_path)


def test_load_bm25_corpus_invalid_utf8_raises_integrity_error(tmp_path: Path) -> None:
    corpus_path = tmp_path / "bad_utf8.jsonl"
    corpus_path.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(IndexIntegrityError, match=r"(?s)bad_utf8\.jsonl.*UTF-8"):
        load_bm25_corpus(corpus_path)


def test_load_bm25_corpus_duplicate_chunk_id_raises_integrity_error(tmp_path: Path) -> None:
    corpus_path = tmp_path / "dup.jsonl"
    entries = [
        json.dumps({"chunk_id": "rbi_doc_001::p0001::c000", "tokens": ["kyc"]}),
        json.dumps({"chunk_id": "rbi_doc_001::p0001::c001", "tokens": ["nbfc"]}),
        json.dumps({"chunk_id": "rbi_doc_001::p0001::c000", "tokens": ["ppi"]}),
    ]
    corpus_path.write_text("\n".join(entries) + "\n", encoding="utf-8")

    with pytest.raises(
        IndexIntegrityError,
        match=r"(?s)dup\.jsonl.*line 3.*duplicate.*line 1",
    ):
        load_bm25_corpus(corpus_path)
