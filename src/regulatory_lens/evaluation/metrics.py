"""Pure deterministic retrieval, latency, and abstention metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence

from regulatory_lens.models import (
    AbstentionMetrics,
    BenchmarkItem,
    RetrievalHit,
    RetrievalMetrics,
    RetrievalMode,
)


def page_ref_from_hit(hit: RetrievalHit) -> str:
    """Format a retrieved hit's provenance as ``{doc_id}::p{page:04d}``."""
    return f"{hit.chunk.doc_id}::p{hit.chunk.page_number:04d}"


def deduplicate_page_refs(hits: Sequence[RetrievalHit], k: int) -> list[str]:
    """Return ordered unique page refs from the top ``k`` hits (earliest rank kept)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    seen: set[str] = set()
    ordered: list[str] = []
    for hit in hits[:k]:
        ref = page_ref_from_hit(hit)
        if ref not in seen:
            seen.add(ref)
            ordered.append(ref)
    return ordered


def compute_latency_stats(latencies_ms: Sequence[float]) -> tuple[float, float]:
    """Return ``(avg_latency_ms, nearest_rank_p95_latency_ms)``."""
    if not latencies_ms:
        return 0.0, 0.0

    for val in latencies_ms:
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Latency values must be finite and >= 0.0, got {val}")

    avg = sum(latencies_ms) / len(latencies_ms)
    sorted_vals = sorted(latencies_ms)
    rank = max(1, math.ceil(0.95 * len(sorted_vals)))
    p95 = float(sorted_vals[rank - 1])
    return float(avg), p95


def compute_retrieval_metrics(
    items: Sequence[BenchmarkItem],
    hits_per_item: Sequence[Sequence[RetrievalHit]],
    *,
    mode: RetrievalMode,
    k: int = 5,
    latencies_ms: Sequence[float] = (),
) -> RetrievalMetrics:
    """Compute page-level retrieval metrics over answerable items per ``EVALUATION_SPEC.md``.

    Uses fixed-K denominator for ``Precision@K`` and nearest-rank p95 latency.
    Non-answerable items are excluded from retrieval scoring.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(items) != len(hits_per_item):
        raise ValueError(
            f"Length mismatch: {len(items)} benchmark items vs {len(hits_per_item)} hit lists"
        )
    if latencies_ms and len(latencies_ms) != len(items):
        raise ValueError(
            f"Length mismatch: {len(items)} benchmark items vs "
            f"{len(latencies_ms)} latency measurements"
        )

    avg_latency, p95_latency = compute_latency_stats(latencies_ms)

    hit_rates: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    reciprocal_ranks: list[float] = []

    for item, hits in zip(items, hits_per_item, strict=True):
        if not item.expected_answerable:
            continue
        if not item.gold_page_refs:
            raise ValueError(
                f"Answerable benchmark item {item.question_id!r} has empty gold_page_refs"
            )

        gold_set = set(item.gold_page_refs)
        retrieved_pages = deduplicate_page_refs(hits, k)
        overlap = gold_set.intersection(retrieved_pages)

        hit_rates.append(1.0 if overlap else 0.0)
        recalls.append(len(overlap) / len(gold_set))
        precisions.append(len(overlap) / k)

        rr = 0.0
        for rank, ref in enumerate(retrieved_pages, start=1):
            if ref in gold_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    num_answerable = len(hit_rates)
    if num_answerable == 0:
        return RetrievalMetrics(
            mode=mode,
            k=k,
            hit_rate_at_k=0.0,
            recall_at_k=0.0,
            precision_at_k=0.0,
            mrr=0.0,
            avg_latency_ms=avg_latency,
            p95_latency_ms=p95_latency,
            num_queries=0,
        )

    return RetrievalMetrics(
        mode=mode,
        k=k,
        hit_rate_at_k=sum(hit_rates) / num_answerable,
        recall_at_k=sum(recalls) / num_answerable,
        precision_at_k=sum(precisions) / num_answerable,
        mrr=sum(reciprocal_ranks) / num_answerable,
        avg_latency_ms=avg_latency,
        p95_latency_ms=p95_latency,
        num_queries=num_answerable,
    )


def compute_abstention_metrics(
    items: Sequence[BenchmarkItem],
    abstained_flags: Sequence[bool],
) -> AbstentionMetrics:
    """Compute TP/FN/TN/FP abstention confusion counts across all benchmark items."""
    if len(items) != len(abstained_flags):
        raise ValueError(
            f"Length mismatch: {len(items)} benchmark items vs "
            f"{len(abstained_flags)} abstained flags"
        )

    tp = fn = tn = fp = 0
    for item, abstained in zip(items, abstained_flags, strict=True):
        if not item.expected_answerable:
            if abstained:
                tp += 1
            else:
                fn += 1
        elif abstained:
            fp += 1
        else:
            tn += 1

    return AbstentionMetrics(
        tp_abstained_unanswerable=tp,
        fn_answered_unanswerable=fn,
        tn_answered_answerable=tn,
        fp_abstained_answerable=fp,
    )
