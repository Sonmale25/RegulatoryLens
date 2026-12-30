"""Offline unit tests for the pre-generation evidence sufficiency gate."""

from __future__ import annotations

import math

import pytest

from regulatory_lens.models import ChunkRecord, DocumentStatus, RetrievalHit, RetrievalMode
from regulatory_lens.retrieval.gate import DEFAULT_MIN_DENSE_SCORE, evaluate_evidence


def _make_hit(
    idx: int = 0,
    *,
    dense_score: float | None = None,
    bm25_score: float | None = None,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
) -> RetrievalHit:
    chunk = ChunkRecord(
        chunk_id=f"rbi_doc_001::p0001::c{idx:03d}",
        doc_id="rbi_doc_001",
        title="Synthetic Test Document",
        document_type="notification",
        status=DocumentStatus.ACTIVE,
        page_number=1,
        chunk_index=idx,
        char_start=0,
        char_end=20,
        text="Synthetic test text.",
    )
    return RetrievalHit(
        chunk=chunk,
        dense_rank=1 if dense_score is not None else None,
        dense_score=dense_score,
        bm25_rank=1 if bm25_score is not None else None,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
        final_rank=idx + 1,
    )


def test_evaluate_evidence_empty_hits_abstains() -> None:
    bundle = evaluate_evidence("What is KYC?", [], mode_requested=RetrievalMode.HYBRID)
    assert bundle.sufficient is False
    assert bundle.insufficient_reason is not None
    assert "No relevant passages" in bundle.insufficient_reason
    assert bundle.hits == []


def test_evaluate_evidence_dense_threshold_and_boundary() -> None:
    below = evaluate_evidence(
        "q",
        [_make_hit(dense_score=DEFAULT_MIN_DENSE_SCORE - 0.01)],
        mode_requested=RetrievalMode.DENSE,
    )
    assert below.sufficient is False
    assert below.insufficient_reason is not None

    exact = evaluate_evidence(
        "q",
        [_make_hit(dense_score=DEFAULT_MIN_DENSE_SCORE)],
        mode_requested=RetrievalMode.DENSE,
    )
    assert exact.sufficient is True
    assert exact.insufficient_reason is None

    above = evaluate_evidence(
        "q",
        [_make_hit(dense_score=0.82)],
        mode_requested=RetrievalMode.DENSE,
    )
    assert above.sufficient is True


def test_evaluate_evidence_bm25_exception_overrides_low_dense_score() -> None:
    hits = [_make_hit(dense_score=0.20, bm25_score=6.5, rrf_score=0.03)]

    without_exception = evaluate_evidence(
        "RBI/2023-24/53",
        hits,
        mode_requested=RetrievalMode.HYBRID,
        min_dense_score=0.35,
        min_bm25_score=None,
    )
    assert without_exception.sufficient is False

    at_boundary = evaluate_evidence(
        "RBI/2023-24/53",
        hits,
        mode_requested=RetrievalMode.HYBRID,
        min_dense_score=0.35,
        min_bm25_score=6.5,
    )
    assert at_boundary.sufficient is True

    below_exception = evaluate_evidence(
        "RBI/2023-24/53",
        hits,
        mode_requested=RetrievalMode.HYBRID,
        min_dense_score=0.35,
        min_bm25_score=7.0,
    )
    assert below_exception.sufficient is False


def test_evaluate_evidence_hybrid_never_compares_rrf_to_dense_threshold() -> None:
    # Only rrf_score populated (no dense_score / bm25_score): must NOT treat rrf_score as dense.
    hits = [_make_hit(rrf_score=0.99)]
    bundle = evaluate_evidence(
        "q",
        hits,
        mode_requested=RetrievalMode.HYBRID,
        min_dense_score=0.35,
    )
    assert bundle.sufficient is False
    assert "lack dense similarity scores" in (bundle.insufficient_reason or "")


def test_evaluate_evidence_bm25_only_mode_does_not_penalize_missing_dense_score() -> None:
    hits = [_make_hit(bm25_score=2.1)]

    default_pass = evaluate_evidence("RBI/2023-24/53", hits, mode_requested=RetrievalMode.BM25)
    assert default_pass.sufficient is True

    strict_fail = evaluate_evidence(
        "RBI/2023-24/53",
        hits,
        mode_requested=RetrievalMode.BM25,
        min_bm25_score=3.0,
    )
    assert strict_fail.sufficient is False
    assert "BM25" in (strict_fail.insufficient_reason or "")


def test_evaluate_evidence_rerank_threshold_respects_fallback_flag() -> None:
    low_rerank = [_make_hit(dense_score=0.80, rerank_score=-1.5)]

    rejected = evaluate_evidence(
        "q",
        low_rerank,
        mode_requested=RetrievalMode.HYBRID_RERANK,
        mode_used=RetrievalMode.HYBRID_RERANK,
        fallback_used=False,
        min_dense_score=0.35,
        min_rerank_score=0.0,
    )
    assert rejected.sufficient is False
    assert "rerank score" in (rejected.insufficient_reason or "")

    # When fallback occurred, rerank threshold must not apply.
    fallback_ok = evaluate_evidence(
        "q",
        low_rerank,
        mode_requested=RetrievalMode.HYBRID_RERANK,
        mode_used=RetrievalMode.HYBRID,
        fallback_used=True,
        min_dense_score=0.35,
        min_rerank_score=0.0,
    )
    assert fallback_ok.sufficient is True

    # Missing rerank_score should not be coerced to 0.0.
    missing_rerank = [_make_hit(dense_score=0.80, rerank_score=None)]
    no_rerank_score = evaluate_evidence(
        "q",
        missing_rerank,
        mode_requested=RetrievalMode.HYBRID_RERANK,
        mode_used=RetrievalMode.HYBRID_RERANK,
        fallback_used=False,
        min_dense_score=0.35,
        min_rerank_score=0.5,
    )
    assert no_rerank_score.sufficient is True


def test_evaluate_evidence_invalid_thresholds_and_immutability() -> None:
    hits = [_make_hit(dense_score=0.75)]
    snapshot = [h.model_dump() for h in hits]

    with pytest.raises(ValueError):
        evaluate_evidence("q", hits, min_dense_score=math.nan)
    with pytest.raises(ValueError):
        evaluate_evidence("q", hits, min_bm25_score=-0.1)
    with pytest.raises(ValueError):
        evaluate_evidence("q", hits, min_rerank_score=math.inf)

    bundle = evaluate_evidence("q", hits, timings_ms={"total_ms": 5.0})
    assert bundle.sufficient is True
    bundle.hits[0].citation_label = "C1"
    assert [h.model_dump() for h in hits] == snapshot
    assert hits[0].citation_label is None
