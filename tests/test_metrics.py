"""Offline unit tests for pure retrieval, latency, and abstention metrics."""

from __future__ import annotations

import math

import pytest

from regulatory_lens.evaluation import (
    compute_abstention_metrics,
    compute_latency_stats,
    compute_retrieval_metrics,
    deduplicate_page_refs,
)
from regulatory_lens.models import (
    BenchmarkItem,
    ChunkRecord,
    DocumentStatus,
    RetrievalHit,
    RetrievalMode,
)


def _make_hit(doc_id: str, page: int, chunk_idx: int = 0, rank: int = 1) -> RetrievalHit:
    chunk = ChunkRecord(
        chunk_id=f"{doc_id}::p{page:04d}::c{chunk_idx:03d}",
        doc_id=doc_id,
        title="Synthetic Document",
        document_type="notification",
        status=DocumentStatus.ACTIVE,
        page_number=page,
        chunk_index=chunk_idx,
        char_start=0,
        char_end=12,
        text="Sample text.",
    )
    return RetrievalHit(chunk=chunk, final_rank=rank)


def _make_item(
    qid: str,
    *,
    answerable: bool = True,
    gold_doc_ids: list[str] | None = None,
    gold_page_refs: list[str] | None = None,
) -> BenchmarkItem:
    if not answerable:
        return BenchmarkItem(
            question_id=qid,
            category="out_of_scope",
            question="Out of scope question?",
            expected_answerable=False,
        )
    docs = gold_doc_ids or ["rbi_doc_001"]
    refs = gold_page_refs or ["rbi_doc_001::p0001"]
    return BenchmarkItem(
        question_id=qid,
        category="factual_single",
        question="Answerable question?",
        expected_answerable=True,
        gold_doc_ids=docs,
        gold_page_refs=refs,
    )


def test_retrieval_metrics_perfect_and_zero() -> None:
    item = _make_item("q001", gold_page_refs=["rbi_doc_001::p0002"])
    perfect_hits = [_make_hit("rbi_doc_001", 2, rank=1)]

    perfect = compute_retrieval_metrics(
        [item],
        [perfect_hits],
        mode=RetrievalMode.HYBRID,
        k=5,
        latencies_ms=[10.0],
    )
    assert perfect.num_queries == 1
    assert perfect.hit_rate_at_k == pytest.approx(1.0)
    assert perfect.recall_at_k == pytest.approx(1.0)
    # Fixed-K denominator: 1 gold page hit / K=5 = 0.2
    assert perfect.precision_at_k == pytest.approx(0.2)
    assert perfect.mrr == pytest.approx(1.0)
    assert perfect.avg_latency_ms == pytest.approx(10.0)
    assert perfect.p95_latency_ms == pytest.approx(10.0)

    miss = compute_retrieval_metrics(
        [item],
        [[_make_hit("rbi_doc_001", 9, rank=1)]],
        mode=RetrievalMode.DENSE,
        k=5,
    )
    assert miss.hit_rate_at_k == 0.0
    assert miss.recall_at_k == 0.0
    assert miss.precision_at_k == 0.0
    assert miss.mrr == 0.0


def test_retrieval_metrics_deduplicates_same_page_and_computes_mrr() -> None:
    item = _make_item(
        "q001",
        gold_doc_ids=["rbi_doc_001"],
        gold_page_refs=["rbi_doc_001::p0002", "rbi_doc_001::p0005"],
    )
    # Multiple chunks from page 1 precede gold page 2 -> after dedup, page 2 is rank 2.
    hits = [
        _make_hit("rbi_doc_001", 1, chunk_idx=0, rank=1),
        _make_hit("rbi_doc_001", 1, chunk_idx=1, rank=2),
        _make_hit("rbi_doc_001", 2, chunk_idx=0, rank=3),
        _make_hit("rbi_doc_001", 2, chunk_idx=1, rank=4),
        _make_hit("rbi_doc_001", 3, chunk_idx=0, rank=5),
    ]
    assert deduplicate_page_refs(hits, k=5) == [
        "rbi_doc_001::p0001",
        "rbi_doc_001::p0002",
        "rbi_doc_001::p0003",
    ]

    metrics = compute_retrieval_metrics([item], [hits], mode=RetrievalMode.HYBRID, k=5)
    assert metrics.hit_rate_at_k == pytest.approx(1.0)
    assert metrics.recall_at_k == pytest.approx(0.5)  # 1 of 2 gold pages hit
    assert metrics.precision_at_k == pytest.approx(0.2)  # 1 / fixed K=5
    assert metrics.mrr == pytest.approx(0.5)  # first gold page at deduplicated rank 2


def test_retrieval_metrics_excludes_unanswerable_and_handles_empty() -> None:
    empty = compute_retrieval_metrics([], [], mode=RetrievalMode.BM25, k=5)
    assert empty.num_queries == 0
    assert empty.hit_rate_at_k == 0.0
    assert empty.avg_latency_ms == 0.0
    assert empty.p95_latency_ms == 0.0

    unanswerable = _make_item("q010", answerable=False)
    only_unans = compute_retrieval_metrics(
        [unanswerable],
        [[_make_hit("rbi_doc_001", 1)]],
        mode=RetrievalMode.HYBRID,
        k=5,
        latencies_ms=[12.0],
    )
    assert only_unans.num_queries == 0
    assert only_unans.avg_latency_ms == pytest.approx(12.0)


def test_latency_stats_nearest_rank_p95() -> None:
    assert compute_latency_stats([]) == (0.0, 0.0)
    vals = [float(i) for i in range(1, 21)]  # 1..20 -> ceil(0.95*20)=19 -> p95=19.0
    avg, p95 = compute_latency_stats(vals)
    assert avg == pytest.approx(10.5)
    assert p95 == pytest.approx(19.0)

    with pytest.raises(ValueError):
        compute_latency_stats([-1.0])
    with pytest.raises(ValueError):
        compute_latency_stats([math.nan])


def test_abstention_metrics_all_four_outcomes() -> None:
    items = [
        _make_item("q001", answerable=False),  # abstained -> TP
        _make_item("q002", answerable=False),  # answered -> FN
        _make_item("q003", answerable=True),  # answered -> TN
        _make_item("q004", answerable=True),  # abstained -> FP
    ]
    flags = [True, False, False, True]
    counts = compute_abstention_metrics(items, flags)

    assert counts.tp_abstained_unanswerable == 1
    assert counts.fn_answered_unanswerable == 1
    assert counts.tn_answered_answerable == 1
    assert counts.fp_abstained_answerable == 1

    with pytest.raises(ValueError, match="mismatch"):
        compute_abstention_metrics(items, [True])


def test_retrieval_metrics_invalid_inputs_and_determinism() -> None:
    item = _make_item("q001")
    with pytest.raises(ValueError):
        compute_retrieval_metrics([item], [[]], mode=RetrievalMode.HYBRID, k=0)
    with pytest.raises(ValueError, match="mismatch"):
        compute_retrieval_metrics([item], [], mode=RetrievalMode.HYBRID, k=5)
    with pytest.raises(ValueError, match="mismatch"):
        compute_retrieval_metrics(
            [item], [[]], mode=RetrievalMode.HYBRID, k=5, latencies_ms=[1.0, 2.0]
        )

    first = compute_retrieval_metrics(
        [item], [[_make_hit("rbi_doc_001", 1)]], mode=RetrievalMode.HYBRID, k=3
    )
    second = compute_retrieval_metrics(
        [item], [[_make_hit("rbi_doc_001", 1)]], mode=RetrievalMode.HYBRID, k=3
    )
    assert first == second
