"""Offline unit tests for the end-to-end ``QueryPipeline`` orchestrator."""

from __future__ import annotations

import pytest

from regulatory_lens.exceptions import IndexIntegrityError
from regulatory_lens.generation.generator import GroundedGenerator
from regulatory_lens.generation.providers import MockLLMProvider
from regulatory_lens.models import (
    AnswerResponse,
    ChunkRecord,
    DocumentStatus,
    RetrievalHit,
    RetrievalMode,
)
from regulatory_lens.pipeline import QueryPipeline


class _FakeRetriever:
    """Deterministic fake retriever recording calls and returning preset hits."""

    def __init__(
        self,
        hits: list[RetrievalHit] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._hits = hits or []
        self._error = error
        self.calls: list[dict[str, object]] = []

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]:
        self.calls.append(
            {
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "rrf_k": rrf_k,
            }
        )
        if self._error is not None:
            raise self._error
        return self._hits


def _make_hit(
    *,
    dense_score: float | None = 0.85,
    bm25_score: float | None = 6.5,
    rrf_score: float | None = 0.032,
) -> RetrievalHit:
    chunk = ChunkRecord(
        chunk_id="rbi_doc_001::p0004::c000",
        doc_id="rbi_doc_001",
        title="Synthetic KYC Direction",
        document_type="master_direction",
        circular_number="RBI/2023-24/53",
        status=DocumentStatus.ACTIVE,
        page_number=4,
        chunk_index=0,
        char_start=0,
        char_end=45,
        text="Customer due diligence is required before onboarding.",
    )
    return RetrievalHit(
        chunk=chunk,
        dense_rank=1 if dense_score is not None else None,
        dense_score=dense_score,
        bm25_rank=1 if bm25_score is not None else None,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
        final_rank=1,
    )


def test_pipeline_end_to_end_grounded_query_and_immutability() -> None:
    hits = [_make_hit(dense_score=0.88, bm25_score=7.0, rrf_score=0.033)]
    hits_snapshot = [h.model_dump() for h in hits]
    retriever = _FakeRetriever(hits)
    provider = MockLLMProvider("Customer due diligence is mandatory [C1].")
    pipeline = QueryPipeline(retriever, GroundedGenerator(provider))

    response = pipeline.run_query(
        "When is customer due diligence required?",
        mode=RetrievalMode.HYBRID,
        top_k=3,
        candidate_k=10,
        rrf_k=60,
    )

    assert isinstance(response, AnswerResponse)
    assert response.abstained is False
    assert response.answer_text == "Customer due diligence is mandatory [C1]."
    assert [c.label for c in response.citations] == ["C1"]
    assert response.citations[0].doc_id == "rbi_doc_001"
    assert response.citations[0].page_number == 4
    assert response.evidence.mode_requested is RetrievalMode.HYBRID
    assert response.evidence.mode_used is RetrievalMode.HYBRID
    assert response.evidence.fallback_used is False
    assert "retrieval_ms" in response.timings_ms
    assert "llm_ms" in response.timings_ms
    assert "total_ms" in response.timings_ms

    assert len(retriever.calls) == 1
    assert retriever.calls[0]["top_k"] == 3
    assert retriever.calls[0]["candidate_k"] == 10
    assert len(provider.calls) == 1

    # Original hits must remain unmutated.
    assert [h.model_dump() for h in hits] == hits_snapshot
    assert hits[0].citation_label is None


def test_pipeline_abstains_without_calling_llm_on_insufficient_or_empty() -> None:
    # Low dense score rejected by gate
    low_retriever = _FakeRetriever([_make_hit(dense_score=0.10, bm25_score=None, rrf_score=0.01)])
    low_provider = MockLLMProvider("Must not run [C1].")
    low_res = QueryPipeline(
        low_retriever,
        GroundedGenerator(low_provider),
        min_dense_score=0.35,
    ).run_query("Unrelated question?")

    assert low_res.abstained is True
    assert low_res.citations == []
    assert low_provider.calls == []
    assert low_res.evidence.sufficient is False

    # Empty retrieval results
    empty_retriever = _FakeRetriever([])
    empty_provider = MockLLMProvider("Must not run [C1].")
    empty_res = QueryPipeline(
        empty_retriever,
        GroundedGenerator(empty_provider),
    ).run_query("Missing topic?")

    assert empty_res.abstained is True
    assert empty_res.citations == []
    assert empty_provider.calls == []
    assert empty_res.evidence.sufficient is False


def test_pipeline_propagates_retrieval_errors() -> None:
    retriever = _FakeRetriever(error=IndexIntegrityError("Corrupt index state"))
    provider = MockLLMProvider("Unused [C1].")
    pipeline = QueryPipeline(retriever, GroundedGenerator(provider))

    with pytest.raises(IndexIntegrityError, match="Corrupt index state"):
        pipeline.run_query("Any question?")
    assert provider.calls == []
