"""Offline unit tests for ``LLMProvider``, ``MockLLMProvider``, and ``GroundedGenerator``."""

from __future__ import annotations

import pytest

from regulatory_lens.exceptions import ProviderUnavailableError
from regulatory_lens.generation.generator import GroundedGenerator
from regulatory_lens.generation.providers import (
    LLMCompletion,
    LLMMessage,
    LLMProvider,
    MockLLMProvider,
)
from regulatory_lens.models import (
    AnswerResponse,
    ChunkRecord,
    DocumentStatus,
    EvidenceBundle,
    RetrievalHit,
    RetrievalMode,
)


def _make_bundle(*, sufficient: bool = True, reason: str | None = None) -> EvidenceBundle:
    hits: list[RetrievalHit] = []
    if sufficient:
        chunk = ChunkRecord(
            chunk_id="rbi_doc_001::p0003::c000",
            doc_id="rbi_doc_001",
            title="Synthetic RBI Circular",
            document_type="notification",
            circular_number="RBI/2023-24/53",
            status=DocumentStatus.ACTIVE,
            page_number=3,
            chunk_index=0,
            char_start=0,
            char_end=37,
            text="Penal charges shall not be capitalized.",
        )
        hits = [
            RetrievalHit(
                chunk=chunk,
                dense_rank=1,
                dense_score=0.88,
                bm25_rank=1,
                bm25_score=6.2,
                rrf_score=0.032,
                final_rank=1,
            )
        ]
    return EvidenceBundle(
        query="Can penal charges be capitalized?",
        mode_requested=RetrievalMode.HYBRID,
        mode_used=RetrievalMode.HYBRID,
        hits=hits,
        sufficient=sufficient,
        insufficient_reason=reason,
        timings_ms={"retrieval_ms": 4.2},
    )


def test_mock_provider_protocol_and_determinism() -> None:
    provider = MockLLMProvider(
        ["First [C1].", "Second [C1]."],
        provider_name="mock-custom",
        model_name="mock-v2",
        latency_ms=1.5,
    )
    assert isinstance(provider, LLMProvider)

    msgs = [LLMMessage(role="system", content="sys"), LLMMessage(role="user", content="usr")]
    c1 = provider.generate(msgs, temperature=0.0, max_tokens=500)
    c2 = provider.generate(msgs, temperature=0.0, max_tokens=500)
    c3 = provider.generate(msgs, temperature=0.0, max_tokens=500)

    assert c1.text == "First [C1]."
    assert c2.text == "Second [C1]."
    assert c3.text == "Second [C1]."  # clamps deterministically at last response
    assert c1.provider_name == "mock-custom"
    assert c1.model_name == "mock-v2"
    assert c1.latency_ms == 1.5
    assert provider.calls[0]["temperature"] == 0.0
    assert provider.calls[0]["max_tokens"] == 500


def test_generator_normal_grounded_response_and_immutability() -> None:
    bundle = _make_bundle(sufficient=True)
    snapshot = bundle.model_dump()
    provider = MockLLMProvider(
        "Penal charges cannot be capitalized [C1].",
        provider_name="mock",
        model_name="mock-v1",
        latency_ms=2.5,
    )
    generator = GroundedGenerator(provider, temperature=0.0, max_tokens=700)

    response = generator.generate(bundle)

    assert isinstance(response, AnswerResponse)
    assert response.abstained is False
    assert response.abstention_reason is None
    assert response.answer_text == "Penal charges cannot be capitalized [C1]."
    assert [c.label for c in response.citations] == ["C1"]
    assert response.citations[0].page_number == 3
    assert response.citations[0].doc_id == "rbi_doc_001"
    assert response.provider_name == "mock"
    assert response.model_name == "mock-v1"
    assert response.warnings == []
    assert response.timings_ms["retrieval_ms"] == 4.2
    assert response.timings_ms["llm_ms"] == 2.5
    assert "total_ms" in response.timings_ms
    # Input EvidenceBundle must not be mutated.
    assert bundle.model_dump() == snapshot
    assert bundle.hits[0].citation_label is None


def test_generator_abstains_without_calling_provider_when_insufficient_or_empty() -> None:
    provider = MockLLMProvider("Should never be called [C1].")
    generator = GroundedGenerator(provider)

    insufficient = _make_bundle(sufficient=False, reason="Top dense score too low.")
    res1 = generator.generate(insufficient)
    assert res1.abstained is True
    assert res1.abstention_reason == "Top dense score too low."
    assert res1.citations == []
    assert provider.calls == []

    # sufficient=True but empty hits still abstains safely without calling provider.
    empty_hits = EvidenceBundle(
        query="Q?",
        mode_requested=RetrievalMode.HYBRID,
        mode_used=RetrievalMode.HYBRID,
        hits=[],
        sufficient=True,
    )
    res2 = generator.generate(empty_hits)
    assert res2.abstained is True
    assert res2.citations == []
    assert provider.calls == []


def test_generator_sentinel_invalid_marker_and_zero_citation_warning() -> None:
    bundle = _make_bundle(sufficient=True)

    sentinel = GroundedGenerator(
        MockLLMProvider("INSUFFICIENT_EVIDENCE: Context lacks fee cap details.")
    ).generate(bundle)
    assert sentinel.abstained is True
    assert sentinel.abstention_reason == "Context lacks fee cap details."
    assert sentinel.citations == []

    bad_marker = GroundedGenerator(MockLLMProvider("See rule [C1] and fabricated [C99].")).generate(
        bundle
    )
    assert bad_marker.abstained is False
    assert "[C99]" not in bad_marker.answer_text
    assert [c.label for c in bad_marker.citations] == ["C1"]
    assert bad_marker.warnings == ["Removed unverified citation marker(s): [C99]"]

    no_cite = GroundedGenerator(MockLLMProvider("Answer with no citation marker.")).generate(bundle)
    assert no_cite.abstained is False
    assert no_cite.citations == []
    assert no_cite.warnings == ["No inline citations detected in model response."]


def test_generator_wraps_provider_errors_and_malformed_completions() -> None:
    bundle = _make_bundle(sufficient=True)

    class _SecretLeakingProvider:
        provider_name = "secret-cloud"
        model_name = "x-1"

        def generate(
            self,
            messages: list[LLMMessage],
            temperature: float = 0.0,
            max_tokens: int = 700,
        ) -> LLMCompletion:
            raise RuntimeError("API key sk-super-secret rejected")

    with pytest.raises(ProviderUnavailableError) as exc_info:
        GroundedGenerator(_SecretLeakingProvider()).generate(bundle)
    assert "sk-super-secret" not in str(exc_info.value)
    assert "secret-cloud" in str(exc_info.value)

    class _MalformedProvider:
        provider_name = "broken"
        model_name = "b-1"

        def generate(
            self,
            messages: list[LLMMessage],
            temperature: float = 0.0,
            max_tokens: int = 700,
        ) -> object:
            return {"not": "an LLMCompletion"}

    with pytest.raises(ProviderUnavailableError, match="malformed completion"):
        GroundedGenerator(_MalformedProvider()).generate(bundle)  # type: ignore[arg-type]
