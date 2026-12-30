"""Pure offline evaluation metrics for RegulatoryLens."""

from regulatory_lens.evaluation.metrics import (
    compute_abstention_metrics,
    compute_latency_stats,
    compute_retrieval_metrics,
    deduplicate_page_refs,
    page_ref_from_hit,
)

__all__ = [
    "compute_abstention_metrics",
    "compute_latency_stats",
    "compute_retrieval_metrics",
    "deduplicate_page_refs",
    "page_ref_from_hit",
]
