"""Grounded answer generator composing prompts, LLM provider, and citation validator."""

from __future__ import annotations

import time

from regulatory_lens.exceptions import ProviderUnavailableError
from regulatory_lens.generation.citations import validate_and_build_citations
from regulatory_lens.generation.prompts import build_evidence_prompt
from regulatory_lens.generation.providers import LLMCompletion, LLMMessage, LLMProvider
from regulatory_lens.models import AnswerResponse, EvidenceBundle

_DEFAULT_ABSTENTION_REASON = "Insufficient evidence in the indexed corpus to answer reliably."


class GroundedGenerator:
    """Generate citation-validated ``AnswerResponse`` outputs from an ``EvidenceBundle``."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> None:
        self._provider = provider
        self._temperature = temperature
        self._max_tokens = max_tokens

    def generate(self, evidence: EvidenceBundle) -> AnswerResponse:
        """Generate a grounded answer or abstain cleanly without mutating ``evidence``."""
        start_total = time.perf_counter()
        timings: dict[str, float] = dict(evidence.timings_ms)
        copied_evidence = evidence.model_copy(deep=True)

        if not copied_evidence.sufficient or not copied_evidence.hits:
            reason = copied_evidence.insufficient_reason or _DEFAULT_ABSTENTION_REASON
            timings["llm_ms"] = 0.0
            timings["total_ms"] = (time.perf_counter() - start_total) * 1000.0
            return AnswerResponse(
                query=copied_evidence.query,
                answer_text=reason,
                abstained=True,
                abstention_reason=reason,
                citations=[],
                evidence=copied_evidence,
                provider_name=self._provider.provider_name,
                model_name=self._provider.model_name,
                warnings=[],
                timings_ms=timings,
            )

        system_prompt, user_prompt, labeled_hits = build_evidence_prompt(
            copied_evidence.query,
            copied_evidence.hits,
        )
        labeled_evidence = copied_evidence.model_copy(update={"hits": labeled_hits})
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]

        start_llm = time.perf_counter()
        try:
            completion = self._provider.generate(
                messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except ProviderUnavailableError:
            raise
        except Exception as exc:
            raise ProviderUnavailableError(
                f"LLM provider {self._provider.provider_name!r} failed during generation "
                f"({type(exc).__name__})."
            ) from exc
        measured_llm_ms = (time.perf_counter() - start_llm) * 1000.0

        if not isinstance(completion, LLMCompletion) or not isinstance(completion.text, str):
            raise ProviderUnavailableError(
                f"LLM provider {self._provider.provider_name!r} returned a malformed completion."
            )

        timings["llm_ms"] = completion.latency_ms if completion.latency_ms > 0 else measured_llm_ms
        validated = validate_and_build_citations(completion.text, labeled_hits)
        timings["total_ms"] = (time.perf_counter() - start_total) * 1000.0

        return AnswerResponse(
            query=copied_evidence.query,
            answer_text=validated.answer_text,
            abstained=validated.abstained,
            abstention_reason=validated.abstention_reason,
            citations=validated.citations,
            evidence=labeled_evidence,
            provider_name=completion.provider_name,
            model_name=completion.model_name,
            warnings=validated.warnings,
            timings_ms=timings,
        )
