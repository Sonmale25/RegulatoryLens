"""Offline test-first unit tests for pure Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import pytest

from regulatory_lens.models import ChunkRecord, DocumentStatus, RetrievalHit
from regulatory_lens.retrieval.rrf import reciprocal_rank_fusion


def _make_chunk(idx: int, doc_id: str = "rbi_doc_001", page: int = 1) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{doc_id}::p{page:04d}::c{idx:03d}",
        doc_id=doc_id,
        title="Synthetic Test Document",
        document_type="notification",
        status=DocumentStatus.PENDING_VERIFICATION,
        page_number=page,
        chunk_index=idx,
        char_start=0,
        char_end=20,
        text=f"Synthetic chunk {idx:03d}.",
    )


def _dense_hit(idx: int, rank: int, score: float) -> RetrievalHit:
    return RetrievalHit(
        chunk=_make_chunk(idx),
        dense_rank=rank,
        dense_score=score,
        final_rank=rank,
    )


def _bm25_hit(idx: int, rank: int, score: float) -> RetrievalHit:
    return RetrievalHit(
        chunk=_make_chunk(idx),
        bm25_rank=rank,
        bm25_score=score,
        final_rank=rank,
    )


def test_rrf_overlapping_lists_exact_formula_default_k() -> None:
    dense_hits = [_dense_hit(0, rank=1, score=0.91), _dense_hit(1, rank=2, score=0.80)]
    bm25_hits = [_bm25_hit(1, rank=1, score=8.5), _bm25_hit(0, rank=2, score=7.2)]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits)

    assert len(fused) == 2
    expected = (1.0 / (60 + 1)) + (1.0 / (60 + 2))
    for hit in fused:
        assert hit.rrf_score == pytest.approx(expected)
    assert [hit.final_rank for hit in fused] == [1, 2]
    # Both have equal score and equal best rank (1); chunk_id breaks tie deterministically.
    assert [hit.chunk.chunk_id for hit in fused] == [
        "rbi_doc_001::p0001::c000",
        "rbi_doc_001::p0001::c001",
    ]


def test_rrf_disjoint_lists_preserve_individual_contributions() -> None:
    dense_hits = [_dense_hit(0, rank=1, score=0.88)]
    bm25_hits = [_bm25_hit(1, rank=1, score=6.4)]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)

    assert len(fused) == 2
    expected = 1.0 / (60 + 1)
    by_id = {hit.chunk.chunk_id: hit for hit in fused}

    d_hit = by_id["rbi_doc_001::p0001::c000"]
    assert d_hit.rrf_score == pytest.approx(expected)
    assert d_hit.dense_rank == 1
    assert d_hit.dense_score == pytest.approx(0.88)
    assert d_hit.bm25_rank is None
    assert d_hit.bm25_score is None

    b_hit = by_id["rbi_doc_001::p0001::c001"]
    assert b_hit.rrf_score == pytest.approx(expected)
    assert b_hit.bm25_rank == 1
    assert b_hit.bm25_score == pytest.approx(6.4)
    assert b_hit.dense_rank is None
    assert b_hit.dense_score is None


def test_rrf_partial_overlap_ranks_common_candidate_first() -> None:
    dense_hits = [
        _dense_hit(0, rank=1, score=0.95),
        _dense_hit(1, rank=2, score=0.85),
    ]
    bm25_hits = [
        _bm25_hit(2, rank=1, score=9.0),
        _bm25_hit(1, rank=2, score=6.0),
    ]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)

    assert [hit.chunk.chunk_id for hit in fused] == [
        "rbi_doc_001::p0001::c001",  # in both: 1/62 + 1/62
        "rbi_doc_001::p0001::c000",  # dense #1: 1/61
        "rbi_doc_001::p0001::c002",  # bm25 #1: 1/61
    ]
    assert [hit.final_rank for hit in fused] == [1, 2, 3]
    assert fused[0].rrf_score == pytest.approx((1.0 / 62) + (1.0 / 62))
    assert fused[1].rrf_score == pytest.approx(1.0 / 61)
    assert fused[2].rrf_score == pytest.approx(1.0 / 61)


def test_rrf_empty_inputs() -> None:
    dense_only = [_dense_hit(0, rank=1, score=0.77)]
    bm25_only = [_bm25_hit(1, rank=1, score=5.5)]

    assert reciprocal_rank_fusion([], []) == []

    from_bm25 = reciprocal_rank_fusion([], bm25_only)
    assert len(from_bm25) == 1
    assert from_bm25[0].chunk.chunk_id == "rbi_doc_001::p0001::c001"
    assert from_bm25[0].rrf_score == pytest.approx(1.0 / 61)
    assert from_bm25[0].dense_rank is None
    assert from_bm25[0].final_rank == 1

    from_dense = reciprocal_rank_fusion(dense_only, [])
    assert len(from_dense) == 1
    assert from_dense[0].chunk.chunk_id == "rbi_doc_001::p0001::c000"
    assert from_dense[0].rrf_score == pytest.approx(1.0 / 61)
    assert from_dense[0].bm25_rank is None
    assert from_dense[0].final_rank == 1


def test_rrf_deterministic_tie_breaking_by_best_rank_then_chunk_id() -> None:
    # c002 has best rank 1 (from bm25), c000 has best rank 1 (from dense).
    dense_hits = [_dense_hit(0, rank=1, score=0.9), _dense_hit(2, rank=3, score=0.7)]
    bm25_hits = [_bm25_hit(2, rank=1, score=9.0), _bm25_hit(0, rank=3, score=7.0)]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)
    assert [h.chunk.chunk_id for h in fused] == [
        "rbi_doc_001::p0001::c000",
        "rbi_doc_001::p0001::c002",
    ]
    assert reciprocal_rank_fusion(dense_hits, bm25_hits, k=60) == fused


def test_rrf_preserves_ranks_and_scores_and_leaves_missing_unset() -> None:
    dense_hits = [_dense_hit(0, rank=1, score=0.91), _dense_hit(1, rank=2, score=0.72)]
    bm25_hits = [_bm25_hit(0, rank=3, score=4.8), _bm25_hit(2, rank=1, score=9.1)]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)
    by_id = {hit.chunk.chunk_id: hit for hit in fused}

    shared = by_id["rbi_doc_001::p0001::c000"]
    assert shared.dense_rank == 1
    assert shared.dense_score == pytest.approx(0.91)
    assert shared.bm25_rank == 3
    assert shared.bm25_score == pytest.approx(4.8)

    only_dense = by_id["rbi_doc_001::p0001::c001"]
    assert only_dense.dense_rank == 2
    assert only_dense.dense_score == pytest.approx(0.72)
    assert only_dense.bm25_rank is None
    assert only_dense.bm25_score is None

    only_bm25 = by_id["rbi_doc_001::p0001::c002"]
    assert only_bm25.bm25_rank == 1
    assert only_bm25.bm25_score == pytest.approx(9.1)
    assert only_bm25.dense_rank is None
    assert only_bm25.dense_score is None


def test_rrf_deduplicates_repeated_chunk_id_within_single_list() -> None:
    # Repeated c000 within dense list should contribute only once (first occurrence).
    dense_hits = [
        _dense_hit(0, rank=1, score=0.95),
        _dense_hit(0, rank=2, score=0.80),
    ]
    bm25_hits = [_bm25_hit(0, rank=1, score=8.0)]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)

    assert len(fused) == 1
    hit = fused[0]
    assert hit.chunk.chunk_id == "rbi_doc_001::p0001::c000"
    assert hit.dense_rank == 1
    assert hit.dense_score == pytest.approx(0.95)
    assert hit.bm25_rank == 1
    assert hit.bm25_score == pytest.approx(8.0)
    assert hit.rrf_score == pytest.approx((1.0 / 61) + (1.0 / 61))


def test_rrf_does_not_mutate_input_lists_or_hits() -> None:
    dense_hits = [_dense_hit(0, rank=1, score=0.9)]
    bm25_hits = [_bm25_hit(0, rank=2, score=5.0)]
    dense_before = [h.model_dump() for h in dense_hits]
    bm25_before = [h.model_dump() for h in bm25_hits]

    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)

    assert len(fused) == 1
    assert [h.model_dump() for h in dense_hits] == dense_before
    assert [h.model_dump() for h in bm25_hits] == bm25_before
    assert dense_hits[0].rrf_score is None
    assert bm25_hits[0].rrf_score is None
