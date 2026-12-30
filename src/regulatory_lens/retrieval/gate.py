"""Pure pre-generation evidence sufficiency gate for abstention control."""

from __future__ import annotations

import math
from collections.abc import Sequence

from regulatory_lens.models import EvidenceBundle, RetrievalHit, RetrievalMode

DEFAULT_MIN_DENSE_SCORE = 0.35  # Provisional placeholder from docs/ARCHITECTURE.md (uncalibrated).


def _validate_threshold(name: str, value: float | None, *, non_negative: bool = False) -> None:
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value}")
    if non_negative and value < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {value}")


def evaluate_evidence(
    query: str,
    hits: Sequence[RetrievalHit],
    *,
    mode_requested: RetrievalMode = RetrievalMode.HYBRID,
    mode_used: RetrievalMode | None = None,
    fallback_used: bool = False,
    min_dense_score: float = DEFAULT_MIN_DENSE_SCORE,
    min_bm25_score: float | None = None,
    min_rerank_score: float | None = None,
    timings_ms: dict[str, float] | None = None,
) -> EvidenceBundle:
    """Evaluate whether retrieved hits are sufficient to proceed to LLM generation.

    Returns a new ``EvidenceBundle`` without mutating ``hits``. Never compares
    incompatible score types (e.g., ``rrf_score`` is never checked against
    ``min_dense_score``) and never coerces missing scores to ``0.0``.
    """
    _validate_threshold("min_dense_score", min_dense_score)
    _validate_threshold("min_bm25_score", min_bm25_score, non_negative=True)
    _validate_threshold("min_rerank_score", min_rerank_score)

    effective_mode = mode_used if mode_used is not None else mode_requested
    copied_hits = [hit.model_copy() for hit in hits]
    copied_timings = dict(timings_ms) if timings_ms is not None else {}

    def _abstain(reason: str) -> EvidenceBundle:
        return EvidenceBundle(
            query=query,
            mode_requested=mode_requested,
            mode_used=effective_mode,
            hits=copied_hits,
            sufficient=False,
            insufficient_reason=reason,
            fallback_used=fallback_used,
            timings_ms=copied_timings,
        )

    def _accept() -> EvidenceBundle:
        return EvidenceBundle(
            query=query,
            mode_requested=mode_requested,
            mode_used=effective_mode,
            hits=copied_hits,
            sufficient=True,
            insufficient_reason=None,
            fallback_used=fallback_used,
            timings_ms=copied_timings,
        )

    if not copied_hits:
        return _abstain("No relevant passages were retrieved from the indexed corpus.")

    # Apply rerank threshold only when reranking actually succeeded and scores exist.
    if (
        effective_mode is RetrievalMode.HYBRID_RERANK
        and not fallback_used
        and min_rerank_score is not None
    ):
        rerank_scores = [h.rerank_score for h in copied_hits if h.rerank_score is not None]
        if rerank_scores:
            top_rerank = max(rerank_scores)
            if top_rerank < min_rerank_score:
                return _abstain(
                    f"Top rerank score ({top_rerank:.4f}) is below minimum threshold "
                    f"({min_rerank_score:.4f})."
                )

    bm25_scores = [h.bm25_score for h in copied_hits if h.bm25_score is not None]
    best_bm25 = max(bm25_scores) if bm25_scores else None

    # In BM25-only mode, dense_score is structurally absent and must not be treated as 0.0.
    if effective_mode is RetrievalMode.BM25:
        if min_bm25_score is None:
            return _accept()
        if best_bm25 is not None and best_bm25 >= min_bm25_score:
            return _accept()
        if best_bm25 is None:
            return _abstain("Retrieved BM25 passages lack score values.")
        return _abstain(
            f"Top BM25 score ({best_bm25:.4f}) is below minimum threshold ({min_bm25_score:.4f})."
        )

    dense_scores = [h.dense_score for h in copied_hits if h.dense_score is not None]
    best_dense = max(dense_scores) if dense_scores else None

    dense_ok = best_dense is not None and best_dense >= min_dense_score
    bm25_exception_ok = (
        min_bm25_score is not None and best_bm25 is not None and best_bm25 >= min_bm25_score
    )

    if dense_ok or bm25_exception_ok:
        return _accept()

    if best_dense is None:
        return _abstain(
            "Retrieved passages lack dense similarity scores and no BM25 exception threshold "
            "was met."
        )

    return _abstain(
        f"Top dense similarity ({best_dense:.4f}) is below minimum threshold "
        f"({min_dense_score:.4f})."
    )
