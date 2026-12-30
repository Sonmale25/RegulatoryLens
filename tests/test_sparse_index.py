"""Offline test-first unit tests for BM25 ``SparseIndex`` search and loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from regulatory_lens.exceptions import IndexIntegrityError
from regulatory_lens.indexing.sparse_index import (
    SparseIndex,
    save_bm25_corpus,
    tokenize_regulatory_text,
)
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


def _sample_chunks() -> list[ChunkRecord]:
    # Five distinct documents keep target term df < N/2 so BM25Okapi IDFs stay positive.
    return [
        _make_chunk(0, "Circular RBI/2023-24/53 covers penal charges in loan accounts."),
        _make_chunk(1, "Section 45-IA applies to registration of non-banking entities."),
        _make_chunk(2, "Master direction on digital payment security controls and logs."),
        _make_chunk(3, "Customer due diligence and KYC record retention obligations."),
        _make_chunk(4, "General governance framework for board oversight committees."),
    ]


def _build_index(chunks: list[ChunkRecord]) -> SparseIndex:
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    tokenized = [tokenize_regulatory_text(chunk.text) for chunk in chunks]
    return SparseIndex(chunk_ids, tokenized)


def test_sparse_index_retrieves_regulatory_identifiers_case_insensitively() -> None:
    index = _build_index(_sample_chunks())

    circular_hits = index.search("rbi/2023-24/53", top_k=3)
    assert circular_hits
    assert circular_hits[0][0] == "rbi_doc_001::p0001::c000"
    assert circular_hits[0][1] > 0.0

    section_hits = index.search("45-ia", top_k=3)
    assert section_hits
    assert section_hits[0][0] == "rbi_doc_001::p0001::c001"
    assert section_hits[0][1] > 0.0

    upper_hits = index.search("RBI/2023-24/53", top_k=3)
    assert upper_hits == circular_hits


def test_sparse_index_empty_whitespace_punctuation_and_unmatched_queries() -> None:
    index = _build_index(_sample_chunks())

    assert index.search("", top_k=5) == []
    assert index.search("   \t\n  ", top_k=5) == []
    assert index.search("... --- /// !?", top_k=5) == []
    assert index.search("completelyabsenttermxyz", top_k=5) == []


def test_sparse_index_empty_corpus_and_all_empty_token_lists() -> None:
    empty_index = SparseIndex([], [])
    assert empty_index.search("kyc", top_k=5) == []

    blank_tokens_index = SparseIndex(
        ["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001"],
        [[], []],
    )
    assert blank_tokens_index.search("kyc", top_k=5) == []


def test_sparse_index_top_k_boundaries() -> None:
    index = _build_index(_sample_chunks())

    assert index.search("kyc", top_k=0) == []
    with pytest.raises(ValueError):
        index.search("kyc", top_k=-1)

    large_hits = index.search("kyc", top_k=50)
    assert len(large_hits) == 1
    assert large_hits[0][0] == "rbi_doc_001::p0001::c003"


def test_sparse_index_rejects_length_mismatch_and_duplicate_ids() -> None:
    with pytest.raises(IndexIntegrityError, match="length"):
        SparseIndex(
            ["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001"],
            [["kyc"]],
        )

    with pytest.raises(IndexIntegrityError, match="duplicate"):
        SparseIndex(
            ["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c000"],
            [["kyc"], ["nbfc"]],
        )


def test_sparse_index_deterministic_tie_breaking_and_repeat_stability() -> None:
    # Identical matching docs produce equal BM25 scores -> sort ascending by chunk_id.
    chunk_ids = [
        "rbi_doc_001::p0001::c002",
        "rbi_doc_001::p0001::c000",
        "rbi_doc_001::p0001::c003",
        "rbi_doc_001::p0001::c004",
        "rbi_doc_001::p0001::c005",
    ]
    corpus = [
        ["kyc", "policy"],
        ["kyc", "policy"],
        ["payments", "rules"],
        ["board", "audit"],
        ["cyber", "logs"],
    ]
    index = SparseIndex(chunk_ids, corpus)

    first = index.search("kyc", top_k=5)
    second = index.search("kyc", top_k=5)
    assert first == second
    assert [cid for cid, _ in first] == [
        "rbi_doc_001::p0001::c000",
        "rbi_doc_001::p0001::c002",
    ]
    assert first[0][1] == pytest.approx(first[1][1])


def test_sparse_index_filters_non_positive_scores() -> None:
    # When every doc contains only 'shared', BM25Okapi computes negative raw scores (-0.549...).
    all_shared_ids = [f"rbi_doc_001::p0001::c{i:03d}" for i in range(4)]
    all_shared_index = SparseIndex(all_shared_ids, [["shared"] for _ in range(4)])
    assert all_shared_index.search("shared", top_k=4) == []

    # Non-matching chunks score 0.0 and must also be excluded from results.
    mixed_corpus = [["shared", f"unique{i}"] for i in range(4)]
    mixed_index = SparseIndex(all_shared_ids, mixed_corpus)
    unique_hits = mixed_index.search("unique2", top_k=4)
    assert [cid for cid, _ in unique_hits] == ["rbi_doc_001::p0001::c002"]
    assert all(score > 0.0 for _, score in unique_hits)


def test_sparse_index_persistence_roundtrip(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    corpus_path = tmp_path / "bm25_corpus.jsonl"
    save_bm25_corpus(corpus_path, chunks)

    loaded = SparseIndex.from_path(corpus_path)
    hits = loaded.search("RBI/2023-24/53", top_k=3)
    assert len(hits) == 1
    assert hits[0][0] == "rbi_doc_001::p0001::c000"
    assert hits[0][1] > 0.0
