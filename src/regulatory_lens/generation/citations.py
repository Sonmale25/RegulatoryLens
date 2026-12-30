"""Deterministic post-generation citation validation and abstention sentinel parsing."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from regulatory_lens.generation.prompts import INSUFFICIENT_EVIDENCE_PREFIX
from regulatory_lens.models import Citation, RetrievalHit

_CITATION_MARKER_RE = re.compile(r"\[C(\d+)\]")
_MULTISPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")


class ValidatedGeneration(BaseModel):
    """Structured result of validating raw LLM output against supplied evidence."""

    answer_text: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _build_citation_from_hit(label: str, hit: RetrievalHit) -> Citation:
    """Construct a ``Citation`` strictly from retrieved ``ChunkRecord`` metadata."""
    chunk = hit.chunk
    return Citation(
        label=label,
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        circular_number=chunk.circular_number,
        issue_date=chunk.issue_date,
        effective_date=chunk.effective_date,
        effective_date_status=chunk.effective_date_status,
        status=chunk.status,
        page_number=chunk.page_number,
        excerpt=chunk.text,
        final_rank=hit.final_rank,
        score_summary={
            "dense": hit.dense_score,
            "bm25": hit.bm25_score,
            "rrf": hit.rrf_score,
            "rerank": hit.rerank_score,
        },
    )


def validate_and_build_citations(
    raw_text: str,
    labeled_hits: Sequence[RetrievalHit],
) -> ValidatedGeneration:
    """Validate inline ``[C*]`` markers and construct deterministic ``Citation`` objects.

    Detects the ``INSUFFICIENT_EVIDENCE:`` prefix as explicit abstention with no
    citations. Strips unknown markers (e.g., ``[C99]``) with a warning, preserves
    valid inline markers, deduplicates ``Citation`` objects in first-seen order,
    and warns when a non-abstained response contains zero valid citations.
    """
    stripped = raw_text.strip()
    if stripped.startswith(INSUFFICIENT_EVIDENCE_PREFIX):
        reason = (
            stripped[len(INSUFFICIENT_EVIDENCE_PREFIX) :].strip()
            or "Insufficient evidence in retrieved passages."
        )
        return ValidatedGeneration(
            answer_text=reason,
            abstained=True,
            abstention_reason=reason,
            citations=[],
            warnings=[],
        )

    hits_by_label: dict[str, RetrievalHit] = {
        hit.citation_label: hit for hit in labeled_hits if hit.citation_label is not None
    }

    valid_labels_seen: list[str] = []
    valid_labels_set: set[str] = set()
    invalid_markers_seen: list[str] = []
    invalid_markers_set: set[str] = set()

    def _replace_marker(match: re.Match[str]) -> str:
        label = f"C{match.group(1)}"
        if label in hits_by_label:
            if label not in valid_labels_set:
                valid_labels_set.add(label)
                valid_labels_seen.append(label)
            return match.group(0)

        marker = match.group(0)
        if marker not in invalid_markers_set:
            invalid_markers_set.add(marker)
            invalid_markers_seen.append(marker)
        return ""

    cleaned = _CITATION_MARKER_RE.sub(_replace_marker, stripped)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned).strip()

    warnings: list[str] = []
    if invalid_markers_seen:
        warnings.append(f"Removed unverified citation marker(s): {', '.join(invalid_markers_seen)}")
    if not valid_labels_seen:
        warnings.append("No inline citations detected in model response.")

    citations = [
        _build_citation_from_hit(label, hits_by_label[label]) for label in valid_labels_seen
    ]

    return ValidatedGeneration(
        answer_text=cleaned,
        abstained=False,
        abstention_reason=None,
        citations=citations,
        warnings=warnings,
    )
