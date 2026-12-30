"""End-to-end query orchestration composing retrieval, sufficiency gate, and generation."""

from __future__ import annotations

import time
from typing import Protocol

from regulatory_lens.generation.generator import GroundedGenerator
from regulatory_lens.models import AnswerResponse, RetrievalHit, RetrievalMode
from regulatory_lens.retrieval.gate import DEFAULT_MIN_DENSE_SCORE, evaluate_evidence


class RetrieverProtocol(Protocol):
    """Minimal retriever interface required by ``QueryPipeline``."""

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]: ...


class QueryPipeline:
    """Reusable orchestrator wiring retrieval -> sufficiency gate -> grounded generation."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        generator: GroundedGenerator,
        *,
        min_dense_score: float = DEFAULT_MIN_DENSE_SCORE,
        min_bm25_score: float | None = None,
        min_rerank_score: float | None = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._min_dense_score = min_dense_score
        self._min_bm25_score = min_bm25_score
        self._min_rerank_score = min_rerank_score

    def run_query(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> AnswerResponse:
        """Execute one query end to end and return a citation-validated ``AnswerResponse``."""
        start_total = time.perf_counter()

        start_retrieval = time.perf_counter()
        hits = self._retriever.retrieve(
            query,
            mode=mode,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        retrieval_ms = (time.perf_counter() - start_retrieval) * 1000.0

        copied_hits = [hit.model_copy(deep=True) for hit in hits]
        evidence = evaluate_evidence(
            query=query,
            hits=copied_hits,
            mode_requested=mode,
            mode_used=mode,
            fallback_used=False,
            min_dense_score=self._min_dense_score,
            min_bm25_score=self._min_bm25_score,
            min_rerank_score=self._min_rerank_score,
            timings_ms={"retrieval_ms": retrieval_ms},
        )

        response = self._generator.generate(evidence)
        updated_timings = dict(response.timings_ms)
        updated_timings["total_ms"] = (time.perf_counter() - start_total) * 1000.0
        return response.model_copy(update={"timings_ms": updated_timings})
