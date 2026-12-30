"""Offline benchmark loader and evaluation runner (retrieval-only and full modes)."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from regulatory_lens.evaluation.metrics import (
    compute_abstention_metrics,
    compute_retrieval_metrics,
)
from regulatory_lens.models import (
    AnswerResponse,
    BenchmarkItem,
    EvalRunReport,
    IndexManifest,
    RetrievalHit,
    RetrievalMetrics,
    RetrievalMode,
)


class EvalRetrieverProtocol(Protocol):
    """Minimal retriever interface required by ``run_retrieval_evaluation``."""

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]: ...


class EvalPipelineProtocol(Protocol):
    """Minimal pipeline interface required by ``run_full_evaluation``."""

    def run_query(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> AnswerResponse: ...


class EvaluationResult(BaseModel):
    """Combined evaluation report and optional manual-review CSV rows."""

    report: EvalRunReport
    evaluation_kind: str
    manual_review_rows: list[dict[str, str]] = Field(default_factory=list)


def _default_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def load_benchmark(path: Path) -> list[BenchmarkItem]:
    """Load and validate a UTF-8 JSONL benchmark of ``BenchmarkItem`` records.

    Blank/whitespace-only lines are skipped while preserving 1-indexed line
    numbers in diagnostics. An empty file returns ``[]``.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Benchmark file not found: {target}")
    if not target.is_file():
        raise ValueError(f"Benchmark path is not a file: {target}")

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Benchmark file {target} is not valid UTF-8") from exc

    items: list[BenchmarkItem] = []
    seen_ids: dict[str, int] = {}

    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Benchmark {target} line {line_no}: malformed JSON ({exc.msg})"
            ) from exc

        if not isinstance(payload, dict):
            raise ValueError(
                f"Benchmark {target} line {line_no}: expected a JSON object, "
                f"got {type(payload).__name__}"
            )

        try:
            item = BenchmarkItem.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(
                f"Benchmark {target} line {line_no}: invalid BenchmarkItem: {exc}"
            ) from exc

        if item.question_id in seen_ids:
            first_line = seen_ids[item.question_id]
            raise ValueError(
                f"Benchmark {target} line {line_no}: duplicate question_id "
                f"{item.question_id!r} (first seen on line {first_line})"
            )

        seen_ids[item.question_id] = line_no
        items.append(item)

    return items


def run_retrieval_evaluation(
    benchmark_items: Sequence[BenchmarkItem],
    retriever: EvalRetrieverProtocol,
    *,
    benchmark_sha256: str,
    index_manifest: IndexManifest,
    modes: Sequence[RetrievalMode] = (
        RetrievalMode.DENSE,
        RetrievalMode.BM25,
        RetrievalMode.HYBRID,
    ),
    k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    run_id: str | None = None,
    notes: Sequence[str] = (),
) -> EvaluationResult:
    """Evaluate retrieval modes offline without invoking any LLM."""
    if not modes:
        raise ValueError("modes must contain at least one RetrievalMode")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if candidate_k < k:
        raise ValueError(f"candidate_k ({candidate_k}) must be >= k ({k})")

    # Perform a single warm-up call excluded from latency measurements when non-empty.
    if benchmark_items:
        _ = retriever.retrieve(
            benchmark_items[0].question,
            mode=modes[0],
            top_k=k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )

    metrics_list: list[RetrievalMetrics] = []
    for mode in modes:
        hits_per_item: list[list[RetrievalHit]] = []
        latencies_ms: list[float] = []
        for item in benchmark_items:
            start = time.perf_counter()
            hits = retriever.retrieve(
                item.question,
                mode=mode,
                top_k=k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
            )
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
            hits_per_item.append(hits)

        metrics_list.append(
            compute_retrieval_metrics(
                benchmark_items,
                hits_per_item,
                mode=mode,
                k=k,
                latencies_ms=latencies_ms,
            )
        )

    all_notes = ["Retrieval-only evaluation; no LLM was invoked.", *notes]
    report = EvalRunReport(
        run_id=run_id or _default_run_id("retrieval"),
        created_at=datetime.now(UTC),
        embedding_model=index_manifest.embedding_model,
        reranker_model=None,
        llm_provider=None,
        llm_model=None,
        benchmark_sha256=benchmark_sha256,
        corpus_manifest_sha256=index_manifest.corpus_manifest_sha256,
        corpus_doc_count=index_manifest.doc_count,
        corpus_chunk_count=index_manifest.chunk_count,
        retrieval_metrics=metrics_list,
        abstention_metrics=None,
        citation_validity_rate=None,
        citation_page_overlap_rate=None,
        notes=all_notes,
    )
    return EvaluationResult(report=report, evaluation_kind="retrieval_only")


def run_full_evaluation(
    benchmark_items: Sequence[BenchmarkItem],
    pipeline: EvalPipelineProtocol,
    *,
    benchmark_sha256: str,
    index_manifest: IndexManifest,
    llm_provider: str,
    llm_model: str,
    mode: RetrievalMode = RetrievalMode.HYBRID,
    k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = 60,
    run_id: str | None = None,
    notes: Sequence[str] = (),
) -> EvaluationResult:
    """Evaluate end-to-end retrieval, abstention, citation overlap, and review export.

    Leaves ``citation_validity_rate`` as ``None`` rather than fabricating counts
    because ``AnswerResponse`` does not expose pre-strip inline marker totals.
    """
    hits_per_item: list[list[RetrievalHit]] = []
    latencies_ms: list[float] = []
    abstained_flags: list[bool] = []
    manual_rows: list[dict[str, str]] = []
    answered_answerable = 0
    page_overlap_hits = 0

    for item in benchmark_items:
        start = time.perf_counter()
        response = pipeline.run_query(
            item.question,
            mode=mode,
            top_k=k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
        )
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        hits_per_item.append(response.evidence.hits)
        abstained_flags.append(response.abstained)

        cited_pages = [f"{c.doc_id}::p{c.page_number:04d}" for c in response.citations]
        if item.expected_answerable and not response.abstained:
            answered_answerable += 1
            if set(cited_pages).intersection(item.gold_page_refs):
                page_overlap_hits += 1

        manual_rows.append(
            {
                "question_id": item.question_id,
                "category": item.category,
                "expected_answerable": str(item.expected_answerable).lower(),
                "question": item.question,
                "abstained": str(response.abstained).lower(),
                "abstention_reason": response.abstention_reason or "",
                "answer_text": response.answer_text,
                "cited_pages": ";".join(cited_pages),
                "warnings": ";".join(response.warnings),
                "gold_answer_notes": item.gold_answer_notes or "",
                "human_score": "",
                "human_notes": "",
            }
        )

    retrieval_metrics = compute_retrieval_metrics(
        benchmark_items,
        hits_per_item,
        mode=mode,
        k=k,
        latencies_ms=latencies_ms,
    )
    abstention_metrics = compute_abstention_metrics(benchmark_items, abstained_flags)
    overlap_rate = page_overlap_hits / answered_answerable if answered_answerable > 0 else None

    all_notes = [
        "citation_validity_rate is null because AnswerResponse does not expose pre-strip "
        "inline marker counts.",
        *notes,
    ]
    report = EvalRunReport(
        run_id=run_id or _default_run_id("full"),
        created_at=datetime.now(UTC),
        embedding_model=index_manifest.embedding_model,
        reranker_model=None,
        llm_provider=llm_provider,
        llm_model=llm_model,
        benchmark_sha256=benchmark_sha256,
        corpus_manifest_sha256=index_manifest.corpus_manifest_sha256,
        corpus_doc_count=index_manifest.doc_count,
        corpus_chunk_count=index_manifest.chunk_count,
        retrieval_metrics=[retrieval_metrics],
        abstention_metrics=abstention_metrics,
        citation_validity_rate=None,
        citation_page_overlap_rate=overlap_rate,
        notes=all_notes,
    )
    return EvaluationResult(
        report=report,
        evaluation_kind="full",
        manual_review_rows=manual_rows,
    )
