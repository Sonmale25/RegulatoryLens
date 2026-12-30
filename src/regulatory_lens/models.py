"""Canonical Pydantic v2 data contracts for RegulatoryLens.

This module defines the shared schemas exchanged between ingestion, indexing,
retrieval, generation, evaluation, and UI layers. It must not import any ML,
PDF, HTTP, database, or UI libraries.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_SHA256_PATTERN = r"^[0-9a-fA-F]{64}$"
_DOC_ID_PATTERN = r"^[a-z0-9_-]{2,}$"
_QUESTION_ID_PATTERN = r"^q\d{3,}$"
_PAGE_REF_RE = re.compile(r"^(?P<doc_id>[a-z0-9_-]+)::p(?P<page>\d{4})$")
_CHUNK_ID_RE = re.compile(r"^(?P<doc_id>[a-z0-9_-]+)::p(?P<page>\d{4})::c(?P<idx>\d{3})$")

BenchmarkCategory = Literal[
    "factual_single",
    "exact_term",
    "multi_page",
    "multi_doc",
    "version_status",
    "unanswerable_in_domain",
    "out_of_scope",
]


def _normalize_utc(value: datetime) -> datetime:
    """Require a timezone-aware datetime and normalize it to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware (UTC).")
    return value.astimezone(UTC)


class DocumentStatus(StrEnum):
    """Lifecycle status of a verified RBI document in the corpus."""

    ACTIVE = "active"
    AMENDED = "amended"
    SUPERSEDED = "superseded"
    DRAFT = "draft"
    PENDING_VERIFICATION = "pending_verification"


class EffectiveDateStatus(StrEnum):
    """Verification state for a document's effective date."""

    VERIFIED = "verified"
    IMMEDIATE_ON_ISSUE = "immediate_on_issue"
    NOT_SPECIFIED = "not_specified"
    PENDING_VERIFICATION = "pending_verification"


class RetrievalMode(StrEnum):
    """Supported retrieval pipeline modes."""

    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class DocumentMetadata(BaseModel):
    """Provenance and lifecycle metadata for a single official RBI PDF."""

    doc_id: str = Field(..., pattern=_DOC_ID_PATTERN, description="Stable slug, e.g. rbi_doc_001")
    regulator: str = Field(default="RBI", pattern=r"^RBI$")
    title: str = Field(..., min_length=1)
    document_type: str = Field(default="pending_verification", min_length=1)
    circular_number: str | None = None
    version_label: str | None = None
    issue_date: date | None = None
    effective_date: date | None = None
    effective_date_status: EffectiveDateStatus = EffectiveDateStatus.PENDING_VERIFICATION
    status: DocumentStatus = DocumentStatus.PENDING_VERIFICATION
    source_url: str = Field(..., min_length=8)
    retrieved_at: datetime | None = None
    file_path: str = Field(..., min_length=1)
    sha256: str = Field(..., pattern=_SHA256_PATTERN)
    page_count: int | None = Field(default=None, ge=1)
    supersedes_doc_id: str | None = None
    amended_by_doc_ids: list[str] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("retrieved_at")
    @classmethod
    def validate_retrieved_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _normalize_utc(value)


class PageRecord(BaseModel):
    """Extracted text content for a single 1-indexed PDF page."""

    doc_id: str = Field(..., pattern=_DOC_ID_PATTERN)
    page_number: int = Field(..., ge=1)
    text: str
    char_count: int = Field(..., ge=0)
    is_low_text: bool = False


class ChunkRecord(BaseModel):
    """Page-scoped text chunk carrying copied document provenance metadata."""

    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., pattern=_DOC_ID_PATTERN)
    title: str = Field(..., min_length=1)
    document_type: str = Field(..., min_length=1)
    circular_number: str | None = None
    issue_date: date | None = None
    effective_date: date | None = None
    effective_date_status: EffectiveDateStatus = EffectiveDateStatus.PENDING_VERIFICATION
    status: DocumentStatus
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    text: str

    @model_validator(mode="after")
    def validate_chunk_invariants(self) -> ChunkRecord:
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start")

        match = _CHUNK_ID_RE.match(self.chunk_id)
        if not match:
            raise ValueError("chunk_id must match format '{doc_id}::p{page:04d}::c{idx:03d}'")
        if match.group("doc_id") != self.doc_id:
            raise ValueError("chunk_id doc_id prefix must match doc_id")
        if int(match.group("page")) != self.page_number:
            raise ValueError("chunk_id page segment must match page_number")
        if int(match.group("idx")) != self.chunk_index:
            raise ValueError("chunk_id chunk segment must match chunk_index")
        return self


class IndexManifest(BaseModel):
    """Integrity and build-configuration manifest for a local retrieval index snapshot."""

    schema_version: str = "1.0"
    built_at: datetime
    embedding_model: str = Field(..., min_length=1)
    embedding_dim: int = Field(..., ge=1)
    normalized: bool = True
    chunk_size: int = Field(..., ge=100)
    chunk_overlap: int = Field(..., ge=0)
    doc_count: int = Field(..., ge=0)
    chunk_count: int = Field(..., ge=0)
    skipped_low_text_pages: int = Field(default=0, ge=0)
    corpus_manifest_sha256: str = Field(..., pattern=_SHA256_PATTERN)

    @field_validator("built_at")
    @classmethod
    def validate_built_at(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def validate_chunk_parameters(self) -> IndexManifest:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"chunk_size ({self.chunk_size})"
            )
        return self


class RetrievalHit(BaseModel):
    """Single ranked chunk candidate with per-stage retrieval ranks and scores."""

    citation_label: str | None = None
    chunk: ChunkRecord
    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    bm25_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_rank: int = Field(..., ge=1)


class EvidenceBundle(BaseModel):
    """Retrieved evidence set passed from retrieval/gate into generation."""

    query: str = Field(..., min_length=1)
    mode_requested: RetrievalMode
    mode_used: RetrievalMode
    hits: list[RetrievalHit]
    sufficient: bool
    insufficient_reason: str | None = None
    fallback_used: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)


class Citation(BaseModel):
    """Deterministic citation built strictly from ChunkRecord metadata."""

    label: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., pattern=_DOC_ID_PATTERN)
    title: str = Field(..., min_length=1)
    circular_number: str | None = None
    issue_date: date | None = None
    effective_date: date | None = None
    effective_date_status: EffectiveDateStatus = EffectiveDateStatus.PENDING_VERIFICATION
    status: DocumentStatus
    page_number: int = Field(..., ge=1)
    excerpt: str
    final_rank: int = Field(..., ge=1)
    score_summary: dict[str, float | None] = Field(default_factory=dict)


class AnswerResponse(BaseModel):
    """Final query response including grounded text, citations, evidence, and timings."""

    query: str = Field(..., min_length=1)
    answer_text: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    evidence: EvidenceBundle
    provider_name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class BenchmarkItem(BaseModel):
    """Manually verified evaluation question with expected answerability and gold refs."""

    question_id: str = Field(..., pattern=_QUESTION_ID_PATTERN)
    category: BenchmarkCategory
    question: str = Field(..., min_length=1, max_length=1000)
    expected_answerable: bool
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_page_refs: list[str] = Field(default_factory=list)
    gold_answer_notes: str | None = None
    verified_by: str = Field(default="pending_verification", min_length=1)
    verified_at: date | None = None

    @model_validator(mode="after")
    def validate_gold_references(self) -> BenchmarkItem:
        if not self.expected_answerable:
            if self.gold_doc_ids or self.gold_page_refs:
                raise ValueError(
                    "Unanswerable items must have empty gold_doc_ids and gold_page_refs"
                )
            return self

        if not self.gold_doc_ids:
            raise ValueError("Answerable items must provide at least one gold_doc_id")
        if not self.gold_page_refs:
            raise ValueError("Answerable items must provide at least one gold_page_ref")

        gold_doc_set = set(self.gold_doc_ids)
        for ref in self.gold_page_refs:
            match = _PAGE_REF_RE.match(ref)
            if not match:
                raise ValueError(f"Invalid gold_page_ref format: {ref!r}")
            page = int(match.group("page"))
            if page < 1:
                raise ValueError(f"gold_page_ref page must be >= 1: {ref!r}")
            if match.group("doc_id") not in gold_doc_set:
                raise ValueError(f"gold_page_ref doc_id not in gold_doc_ids: {ref!r}")
        return self


class RetrievalMetrics(BaseModel):
    """Aggregated retrieval metrics for a single mode and cutoff K."""

    mode: RetrievalMode
    k: int = Field(..., ge=1)
    hit_rate_at_k: float = Field(..., ge=0.0, le=1.0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr: float = Field(..., ge=0.0, le=1.0)
    avg_latency_ms: float = Field(..., ge=0.0)
    p95_latency_ms: float = Field(..., ge=0.0)
    num_queries: int = Field(..., ge=0)


class AbstentionMetrics(BaseModel):
    """Confusion counts for expected answerability versus abstention decisions."""

    tp_abstained_unanswerable: int = Field(default=0, ge=0)
    fn_answered_unanswerable: int = Field(default=0, ge=0)
    tn_answered_answerable: int = Field(default=0, ge=0)
    fp_abstained_answerable: int = Field(default=0, ge=0)


class EvalRunReport(BaseModel):
    """Serializable summary report produced by an evaluation harness run."""

    run_id: str = Field(..., min_length=1)
    created_at: datetime
    embedding_model: str = Field(..., min_length=1)
    reranker_model: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    benchmark_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    corpus_manifest_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    corpus_doc_count: int = Field(..., ge=0)
    corpus_chunk_count: int = Field(..., ge=0)
    retrieval_metrics: list[RetrievalMetrics]
    abstention_metrics: AbstentionMetrics | None = None
    citation_validity_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_page_overlap_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        return _normalize_utc(value)
