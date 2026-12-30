"""Pure Reciprocal Rank Fusion (RRF) for merging dense and sparse retrieval hits."""

from __future__ import annotations

from collections.abc import Sequence

from regulatory_lens.models import RetrievalHit


def reciprocal_rank_fusion(
    dense_hits: Sequence[RetrievalHit],
    bm25_hits: Sequence[RetrievalHit],
    k: int = 60,
) -> list[RetrievalHit]:
    """Merge already-ranked dense and BM25 hit lists using Reciprocal Rank Fusion.

    Each retriever contributes ``1.0 / (k + rank)`` using the candidate's 1-based
    position in that list. Duplicate ``chunk_id`` entries within a single input
    list are ignored after their first occurrence. Ties are broken deterministically
    by best available retriever rank, then lexicographical ``chunk_id``.

    Returns new ``RetrievalHit`` instances without mutating inputs.

    Raises:
        ValueError: If ``k < 0``.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be >= 0, got {k}")

    merged: dict[str, dict[str, object]] = {}

    seen_dense: set[str] = set()
    for rank, hit in enumerate(dense_hits, start=1):
        chunk_id = hit.chunk.chunk_id
        if chunk_id in seen_dense:
            continue
        seen_dense.add(chunk_id)

        merged[chunk_id] = {
            "base_hit": hit,
            "dense_rank": hit.dense_rank if hit.dense_rank is not None else rank,
            "dense_score": hit.dense_score,
            "bm25_rank": None,
            "bm25_score": None,
            "rrf_score": 1.0 / (k + rank),
        }

    seen_bm25: set[str] = set()
    for rank, hit in enumerate(bm25_hits, start=1):
        chunk_id = hit.chunk.chunk_id
        if chunk_id in seen_bm25:
            continue
        seen_bm25.add(chunk_id)

        contribution = 1.0 / (k + rank)
        bm25_rank = hit.bm25_rank if hit.bm25_rank is not None else rank
        existing = merged.get(chunk_id)
        if existing is None:
            merged[chunk_id] = {
                "base_hit": hit,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": bm25_rank,
                "bm25_score": hit.bm25_score,
                "rrf_score": contribution,
            }
        else:
            existing["bm25_rank"] = bm25_rank
            existing["bm25_score"] = hit.bm25_score
            existing["rrf_score"] = float(existing["rrf_score"]) + contribution

    def _sort_key(item: tuple[str, dict[str, object]]) -> tuple[float, int, str]:
        chunk_id, entry = item
        ranks = [r for r in (entry["dense_rank"], entry["bm25_rank"]) if isinstance(r, int)]
        return (-float(entry["rrf_score"]), min(ranks), chunk_id)

    ordered = sorted(merged.items(), key=_sort_key)

    fused: list[RetrievalHit] = []
    for final_rank, (_, entry) in enumerate(ordered, start=1):
        base_hit: RetrievalHit = entry["base_hit"]  # type: ignore[assignment]
        fused.append(
            base_hit.model_copy(
                update={
                    "dense_rank": entry["dense_rank"],
                    "dense_score": entry["dense_score"],
                    "bm25_rank": entry["bm25_rank"],
                    "bm25_score": entry["bm25_score"],
                    "rrf_score": float(entry["rrf_score"]),
                    "final_rank": final_rank,
                }
            )
        )

    return fused
