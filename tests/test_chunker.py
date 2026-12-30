"""Offline test-first unit tests for deterministic page-scoped chunking."""

from __future__ import annotations

from datetime import date

import pytest

from regulatory_lens.ingestion.chunker import chunk_document
from regulatory_lens.models import (
    ChunkRecord,
    DocumentMetadata,
    DocumentStatus,
    EffectiveDateStatus,
    PageRecord,
)

VALID_SHA256 = "b" * 64


def _make_metadata(**overrides: object) -> DocumentMetadata:
    data: dict[str, object] = {
        "doc_id": "rbi_doc_010",
        "title": "Synthetic Regulatory Direction",
        "document_type": "master_direction",
        "circular_number": "RBI/2025-26/01",
        "issue_date": date(2025, 5, 8),
        "effective_date": date(2025, 6, 1),
        "effective_date_status": EffectiveDateStatus.VERIFIED,
        "status": DocumentStatus.ACTIVE,
        "source_url": "https://www.rbi.org.in/example",
        "file_path": "data/raw/rbi_doc_010.pdf",
        "sha256": VALID_SHA256,
    }
    data.update(overrides)
    return DocumentMetadata(**data)


def _make_page(page_number: int, text: str, *, is_low_text: bool = False) -> PageRecord:
    return PageRecord(
        doc_id="rbi_doc_010",
        page_number=page_number,
        text=text,
        char_count=len(text),
        is_low_text=is_low_text,
    )


def _group_by_page(chunks: list[ChunkRecord]) -> dict[int, list[ChunkRecord]]:
    grouped: dict[int, list[ChunkRecord]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.page_number, []).append(chunk)
    return grouped


def test_chunk_document_page_isolation_and_deterministic_ids() -> None:
    meta = _make_metadata()
    page1_text = "Paragraph one on page one. " * 25
    page2_text = "Paragraph two on page two. " * 25
    pages = [_make_page(1, page1_text), _make_page(2, page2_text)]

    chunks = chunk_document(meta, pages, chunk_size=200, chunk_overlap=40)
    assert chunks

    # Repeat call must be deterministic.
    assert chunk_document(meta, pages, chunk_size=200, chunk_overlap=40) == chunks

    grouped = _group_by_page(chunks)
    assert list(grouped.keys()) == [1, 2]

    for page_num, page_text in [(1, page1_text), (2, page2_text)]:
        page_chunks = grouped[page_num]
        assert len(page_chunks) >= 2
        assert [c.chunk_index for c in page_chunks] == list(range(len(page_chunks)))
        for idx, chunk in enumerate(page_chunks):
            assert chunk.chunk_id == f"rbi_doc_010::p{page_num:04d}::c{idx:03d}"
            assert page_text[chunk.char_start : chunk.char_end] == chunk.text
            assert len(chunk.text) <= 200

    assert all("page two" not in c.text for c in grouped[1])
    assert all("page one" not in c.text for c in grouped[2])


def test_chunk_document_skips_low_text_empty_and_whitespace_pages() -> None:
    meta = _make_metadata()
    eligible_text = "Substantive regulatory guidance requiring extraction and chunking."
    pages = [
        _make_page(1, "Short flagged page text.", is_low_text=True),
        _make_page(2, ""),
        _make_page(3, "   \n\t\n  "),
        _make_page(4, eligible_text, is_low_text=False),
    ]

    chunks = chunk_document(meta, pages, chunk_size=200, chunk_overlap=40)

    assert len(chunks) == 1
    assert chunks[0].page_number == 4
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_id == "rbi_doc_010::p0004::c000"
    assert eligible_text[chunks[0].char_start : chunks[0].char_end] == chunks[0].text


def test_chunk_document_overlap_offsets_and_full_coverage() -> None:
    meta = _make_metadata()
    text = "\n\n".join(
        f"Clause {i}: Regulated entities shall maintain complete verifiable records."
        for i in range(1, 12)
    )
    pages = [_make_page(1, text)]

    chunks = chunk_document(meta, pages, chunk_size=220, chunk_overlap=50)
    assert len(chunks) >= 2

    # First chunk starts at beginning and last chunk reaches end (ignoring trailing whitespace).
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text)

    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert 0 <= prev.char_start <= prev.char_end <= len(text)
        assert 0 <= curr.char_start <= curr.char_end <= len(text)
        assert text[prev.char_start : prev.char_end] == prev.text
        assert text[curr.char_start : curr.char_end] == curr.text
        # Forward progress without gaps and with intentional overlap.
        assert curr.char_start > prev.char_start
        assert curr.char_end > prev.char_end
        assert curr.char_start < prev.char_end


def test_chunk_document_splits_long_unbroken_text_with_overlap() -> None:
    meta = _make_metadata()
    unbroken = "X" * 520
    pages = [_make_page(1, unbroken)]

    chunks = chunk_document(meta, pages, chunk_size=150, chunk_overlap=30)
    assert len(chunks) >= 4

    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(unbroken)
    for chunk in chunks:
        assert 1 <= len(chunk.text) <= 150
        assert unbroken[chunk.char_start : chunk.char_end] == chunk.text

    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr.char_start > prev.char_start
        overlap_len = prev.char_end - curr.char_start
        assert overlap_len == 30


def test_chunk_document_propagates_all_metadata_fields() -> None:
    meta = _make_metadata(
        doc_id="rbi_meta_042",
        title="Master Direction – Synthetic Test",
        document_type="master_direction",
        circular_number="RBI/2024-25/99",
        issue_date=date(2024, 10, 15),
        effective_date=date(2025, 1, 1),
        effective_date_status=EffectiveDateStatus.VERIFIED,
        status=DocumentStatus.AMENDED,
    )
    page = PageRecord(
        doc_id="rbi_meta_042",
        page_number=7,
        text="Metadata propagation check passage.",
        char_count=35,
    )

    chunks = chunk_document(meta, [page], chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 1
    chunk = chunks[0]

    assert chunk.doc_id == meta.doc_id
    assert chunk.title == meta.title
    assert chunk.document_type == meta.document_type
    assert chunk.circular_number == meta.circular_number
    assert chunk.issue_date == meta.issue_date
    assert chunk.effective_date == meta.effective_date
    assert chunk.effective_date_status == meta.effective_date_status
    assert chunk.status == meta.status
    assert chunk.page_number == 7
    assert chunk.chunk_id == "rbi_meta_042::p0007::c000"


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_chunk_document_rejects_invalid_chunk_parameters(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    meta = _make_metadata()
    pages = [_make_page(1, "Valid text for parameter validation.")]

    with pytest.raises(ValueError):
        chunk_document(meta, pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_chunk_document_minimum_chunk_size() -> None:
    meta = _make_metadata()
    text = "ABC"
    pages = [_make_page(1, text)]

    chunks = chunk_document(meta, pages, chunk_size=1, chunk_overlap=0)
    assert [c.text for c in chunks] == ["A", "B", "C"]
    assert [(c.char_start, c.char_end) for c in chunks] == [(0, 1), (1, 2), (2, 3)]


def test_chunk_document_preserves_supplied_page_order() -> None:
    meta = _make_metadata()
    pages = [
        _make_page(5, "First supplied page (page number five)."),
        _make_page(2, "Second supplied page (page number two)."),
        _make_page(9, "Third supplied page (page number nine)."),
    ]

    chunks = chunk_document(meta, pages, chunk_size=200, chunk_overlap=20)
    assert [c.page_number for c in chunks] == [5, 2, 9]
