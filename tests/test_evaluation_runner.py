"""Offline unit tests for benchmark loading, evaluation runner, and report writers."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from regulatory_lens.evaluation.reporter import MANUAL_REVIEW_COLUMNS, write_eval_reports
from regulatory_lens.evaluation.runner import (
    load_benchmark,
    run_full_evaluation,
    run_retrieval_evaluation,
)
from regulatory_lens.models import (
    AnswerResponse,
    BenchmarkItem,
    ChunkRecord,
    Citation,
    DocumentStatus,
    EvalRunReport,
    EvidenceBundle,
    IndexManifest,
    RetrievalHit,
    RetrievalMode,
)

VALID_SHA256 = "c" * 64


def _make_manifest() -> IndexManifest:
    return IndexManifest(
        built_at=datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC),
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dim=384,
        chunk_size=1000,
        chunk_overlap=180,
        doc_count=2,
        chunk_count=10,
        corpus_manifest_sha256=VALID_SHA256,
    )


def _make_hit(doc_id: str, page: int, rank: int = 1) -> RetrievalHit:
    chunk = ChunkRecord(
        chunk_id=f"{doc_id}::p{page:04d}::c000",
        doc_id=doc_id,
        title=f"Title {doc_id}",
        document_type="notification",
        status=DocumentStatus.ACTIVE,
        page_number=page,
        chunk_index=0,
        char_start=0,
        char_end=15,
        text="Synthetic text.",
    )
    return RetrievalHit(chunk=chunk, dense_score=0.85, final_rank=rank)


class _FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[RetrievalMode] = []

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]:
        self.calls.append(mode)
        if mode is RetrievalMode.DENSE:
            return [_make_hit("rbi_doc_001", 2, rank=1)]
        if mode is RetrievalMode.BM25:
            return [_make_hit("rbi_doc_001", 9, rank=1)]
        return [_make_hit("rbi_doc_001", 2, rank=1)]


class _FakePipeline:
    def run_query(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 5,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> AnswerResponse:
        if "SEBI" in query:
            bundle = EvidenceBundle(
                query=query,
                mode_requested=mode,
                mode_used=mode,
                hits=[],
                sufficient=False,
                insufficient_reason="Out of scope.",
            )
            return AnswerResponse(
                query=query,
                answer_text="Out of scope.",
                abstained=True,
                abstention_reason="Out of scope.",
                citations=[],
                evidence=bundle,
                provider_name="mock",
                model_name="mock-v1",
            )
        hit = _make_hit("rbi_doc_001", 2, rank=1)
        bundle = EvidenceBundle(
            query=query,
            mode_requested=mode,
            mode_used=mode,
            hits=[hit],
            sufficient=True,
        )
        citation = Citation(
            label="C1",
            chunk_id=hit.chunk.chunk_id,
            doc_id=hit.chunk.doc_id,
            title=hit.chunk.title,
            status=hit.chunk.status,
            page_number=2,
            excerpt=hit.chunk.text,
            final_rank=1,
        )
        return AnswerResponse(
            query=query,
            answer_text="Supported answer [C1].",
            abstained=False,
            citations=[citation],
            evidence=bundle,
            provider_name="mock",
            model_name="mock-v1",
        )


def _sample_items() -> list[BenchmarkItem]:
    return [
        BenchmarkItem(
            question_id="q001",
            category="factual_single",
            question="What does page 2 state?",
            expected_answerable=True,
            gold_doc_ids=["rbi_doc_001"],
            gold_page_refs=["rbi_doc_001::p0002"],
            verified_by="tester",
        ),
        BenchmarkItem(
            question_id="q002",
            category="out_of_scope",
            question="What is a SEBI rule?",
            expected_answerable=False,
            verified_by="tester",
        ),
    ]


def test_load_benchmark_valid_empty_and_errors(tmp_path: Path) -> None:
    items = _sample_items()
    bench_path = tmp_path / "eval_benchmark.jsonl"
    bench_path.write_text(
        "\n".join(item.model_dump_json() for item in items) + "\n",
        encoding="utf-8",
    )
    assert load_benchmark(bench_path) == items

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert load_benchmark(empty) == []

    with pytest.raises(FileNotFoundError):
        load_benchmark(tmp_path / "missing.jsonl")

    malformed = tmp_path / "bad.jsonl"
    malformed.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_benchmark(malformed)

    dup = tmp_path / "dup.jsonl"
    dup.write_text(
        items[0].model_dump_json() + "\n" + items[0].model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"(?s)line 2.*duplicate.*line 1"):
        load_benchmark(dup)


def test_run_retrieval_evaluation_and_report_outputs(tmp_path: Path) -> None:
    retriever = _FakeRetriever()
    items = _sample_items()
    result = run_retrieval_evaluation(
        items,
        retriever,
        benchmark_sha256=VALID_SHA256,
        index_manifest=_make_manifest(),
        k=5,
        candidate_k=10,
        run_id="ret_test_001",
    )

    assert result.evaluation_kind == "retrieval_only"
    assert result.report.llm_provider is None
    assert result.report.abstention_metrics is None
    assert result.report.citation_validity_rate is None
    # 1 warm-up call + 2 queries * 3 modes = 7 calls
    assert len(retriever.calls) == 7

    by_mode = {m.mode: m for m in result.report.retrieval_metrics}
    assert by_mode[RetrievalMode.DENSE].hit_rate_at_k == pytest.approx(1.0)
    assert by_mode[RetrievalMode.BM25].hit_rate_at_k == pytest.approx(0.0)
    assert by_mode[RetrievalMode.HYBRID].hit_rate_at_k == pytest.approx(1.0)

    reports_dir = tmp_path / "reports"
    outputs = write_eval_reports(result, reports_dir)
    assert set(outputs) == {"json", "markdown"}
    reloaded = EvalRunReport.model_validate_json(outputs["json"].read_text(encoding="utf-8"))
    assert reloaded == result.report
    md_text = outputs["markdown"].read_text(encoding="utf-8")
    assert "Retrieval-Only Evaluation" in md_text
    assert VALID_SHA256 in md_text

    # Refuses to overwrite existing report with same run_id.
    with pytest.raises(FileExistsError):
        write_eval_reports(result, reports_dir)


def test_run_full_evaluation_and_manual_review_csv(tmp_path: Path) -> None:
    items = _sample_items()
    result = run_full_evaluation(
        items,
        _FakePipeline(),
        benchmark_sha256=VALID_SHA256,
        index_manifest=_make_manifest(),
        llm_provider="mock",
        llm_model="mock-v1",
        run_id="full_test_001",
    )

    assert result.evaluation_kind == "full"
    assert result.report.abstention_metrics is not None
    assert result.report.abstention_metrics.tp_abstained_unanswerable == 1
    assert result.report.abstention_metrics.tn_answered_answerable == 1
    assert result.report.citation_validity_rate is None  # not fabricated post-strip
    assert result.report.citation_page_overlap_rate == pytest.approx(1.0)

    outputs = write_eval_reports(result, tmp_path / "reports")
    assert set(outputs) == {"json", "markdown", "manual_review_csv"}
    with outputs["manual_review_csv"].open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == MANUAL_REVIEW_COLUMNS
        rows = list(reader)
    assert len(rows) == 2
    assert rows[0]["cited_pages"] == "rbi_doc_001::p0002"
    assert rows[1]["abstained"] == "true"


def test_reporter_rejects_unsafe_run_id(tmp_path: Path) -> None:
    result = run_retrieval_evaluation(
        [],
        _FakeRetriever(),
        benchmark_sha256=VALID_SHA256,
        index_manifest=_make_manifest(),
        run_id="../escape",
    )
    with pytest.raises(ValueError, match="Unsafe run_id"):
        write_eval_reports(result, tmp_path / "reports")
    assert not (tmp_path / "reports").exists()
    assert json.loads(result.report.model_dump_json())["corpus_doc_count"] == 2
