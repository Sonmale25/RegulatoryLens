"""Provider-agnostic LLM protocol and deterministic offline ``MockLLMProvider``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    """Single role-scoped message passed to an ``LLMProvider``."""

    role: Literal["system", "user"]
    content: str


class LLMCompletion(BaseModel):
    """Structured completion returned by an ``LLMProvider``."""

    text: str
    provider_name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    latency_ms: float = Field(..., ge=0.0)


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interchangeable interface implemented by all LLM adapters."""

    provider_name: str
    model_name: str

    def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMCompletion: ...


class MockLLMProvider:
    """Deterministic offline provider for unit tests and local dry runs."""

    def __init__(
        self,
        response_text: str | Sequence[str] = "Mock grounded response [C1].",
        *,
        provider_name: str = "mock",
        model_name: str = "mock-deterministic",
        latency_ms: float = 0.0,
    ) -> None:
        if isinstance(response_text, str):
            self._responses = [response_text]
        else:
            if not response_text:
                raise ValueError("response_text sequence must not be empty")
            self._responses = list(response_text)
        self.provider_name = provider_name
        self.model_name = model_name
        self._latency_ms = latency_ms
        self._call_index = 0
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMCompletion:
        """Record call metadata and return the next configured deterministic response."""
        self.calls.append(
            {
                "messages": [msg.model_copy() for msg in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        text = self._responses[min(self._call_index, len(self._responses) - 1)]
        self._call_index += 1
        return LLMCompletion(
            text=text,
            provider_name=self.provider_name,
            model_name=self.model_name,
            latency_ms=self._latency_ms,
        )
