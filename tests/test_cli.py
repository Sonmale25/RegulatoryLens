"""Offline unit tests for ``regulatory_lens.cli`` (test-first)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from regulatory_lens.cli import main
from regulatory_lens.config import Settings
from regulatory_lens.evaluation.runner import EvaluationResult
from regulatory_lens.exceptions import (
    IndexNotReadyError,
    ManifestValidationError,
)
from regulatory_lens.indexing.builder import IndexBuildResult
from regulatory_lens.ingestion.batch import BatchIngestionResult, DocumentFailure
from regulatory_lens.models import (
    AbstentionMetrics,
    AnswerResponse,
    BenchmarkItem,
    ChunkRecord,
    Citation,
    DocumentStatus,
    EvalRunReport,
    EvidenceBundle,
    IndexManifest,
    RetrievalHit,
    RetrievalMetrics,
    RetrievalMode,
)

VALID_SHA256 = "a" * 64


def _make_settings(tmp_path: Path, *, llm_provider: str = "mock") -> Settings:
    return Settings(
        project_root=tmp_path,
        llm_provider=llm_provider,
        openai_api_key="sk-super-secret-value-123456",
        gemini_api_key="AIzaSySuperSecretValue123456789",
    )


def _make_manifest() -> IndexManifest:
    return IndexManifest(
        built_at=datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC),
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dim=384,
        chunk_size=1000,
        chunk_overlap=180,
        doc_count=2,
        chunk_count=10,
        skipped_low_text_pages=1,
        corpus_manifest_sha256=VALID_SHA256,
    )


def _make_build_result(
    index_dir: Path,
    *,
    failures: list[DocumentFailure] | None = None,
) -> IndexBuildResult:
    failure_list = failures or []
    manifest = _make_manifest()
    succeeded = manifest.doc_count
    ingestion = BatchIngestionResult(
        documents_total=succeeded + len(failure_list),
        documents_succeeded=succeeded,
        documents_failed=len(failure_list),
        total_page_count=5,
        low_text_page_count=1,
        documents=[],
        failures=failure_list,
    )
    return IndexBuildResult(
        manifest=manifest,
        ingestion=ingestion,
        index_dir=index_dir,
        artifacts={
            "chunks": index_dir / "chunks.jsonl",
            "faiss_index": index_dir / "faiss.index",
            "faiss_ids": index_dir / "faiss.index.ids.json",
            "bm25_corpus": index_dir / "bm25_corpus.jsonl",
            "index_manifest": index_dir / "index_manifest.json",
        },
    )


def _make_hit(doc_id: str = "rbi_doc_001", page: int = 2) -> RetrievalHit:
    chunk = ChunkRecord(
        chunk_id=f"{doc_id}::p{page:04d}::c000",
        doc_id=doc_id,
        title="Master Direction KYC",
        document_type="master_direction",
        status=DocumentStatus.ACTIVE,
        page_number=page,
        chunk_index=0,
        char_start=0,
        char_end=22,
        text="KYC verification rule.",
    )
    return RetrievalHit(chunk=chunk, dense_rank=1, dense_score=0.91, final_rank=1)


def _make_answer_response(
    query: str,
    *,
    abstained: bool = False,
    warnings: list[str] | None = None,
) -> AnswerResponse:
    hit = _make_hit()
    bundle = EvidenceBundle(
        query=query,
        mode_requested=RetrievalMode.HYBRID,
        mode_used=RetrievalMode.HYBRID,
        hits=[] if abstained else [hit],
        sufficient=not abstained,
        insufficient_reason="No sufficient evidence." if abstained else None,
        timings_ms={"retrieval_ms": 4.2},
    )
    citations = (
        []
        if abstained
        else [
            Citation(
                label="C1",
                chunk_id=hit.chunk.chunk_id,
                doc_id=hit.chunk.doc_id,
                title=hit.chunk.title,
                status=hit.chunk.status,
                page_number=hit.chunk.page_number,
                excerpt=hit.chunk.text,
                final_rank=1,
            )
        ]
    )
    return AnswerResponse(
        query=query,
        answer_text="No sufficient evidence." if abstained else "KYC applies [C1].",
        abstained=abstained,
        abstention_reason="No sufficient evidence." if abstained else None,
        citations=citations,
        evidence=bundle,
        provider_name="mock",
        model_name="mock-deterministic",
        warnings=warnings or [],
        timings_ms={"retrieval_ms": 4.2, "llm_ms": 0.1, "total_ms": 4.5},
    )


class _FakeRetriever:
    def __init__(
        self, manifest: IndexManifest | None = None, hits: list[RetrievalHit] | None = None
    ):
        self.manifest = manifest or _make_manifest()
        self._hits = [_make_hit()] if hits is None else hits
        self.calls: list[dict[str, Any]] = []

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
        return self._hits


def _patch_retriever(monkeypatch: pytest.MonkeyPatch, retriever: _FakeRetriever) -> None:
    class _StubHybridRetriever:
        @classmethod
        def from_index_dir(cls, index_dir: Path, *, embedder: Any = None, settings: Any = None):
            return retriever

    monkeypatch.setattr("regulatory_lens.cli.HybridRetriever", _StubHybridRetriever)


def _sample_benchmark() -> list[BenchmarkItem]:
    return [
        BenchmarkItem(
            question_id="q001",
            category="factual_single",
            question="What does KYC require?",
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


def _make_eval_result(kind: str = "retrieval_only") -> EvaluationResult:
    retrieval = RetrievalMetrics(
        mode=RetrievalMode.HYBRID,
        k=5,
        hit_rate_at_k=1.0,
        recall_at_k=1.0,
        precision_at_k=0.2,
        mrr=1.0,
        avg_latency_ms=3.5,
        p95_latency_ms=4.0,
        num_queries=1,
    )
    abstention = (
        None
        if kind == "retrieval_only"
        else AbstentionMetrics(
            tp_abstained_unanswerable=1,
            fn_answered_unanswerable=0,
            tn_answered_answerable=1,
            fp_abstained_answerable=0,
        )
    )
    report = EvalRunReport(
        run_id="eval_test_001",
        created_at=datetime(2026, 12, 29, 12, 0, 0, tzinfo=UTC),
        embedding_model="BAAI/bge-small-en-v1.5",
        llm_provider=None if kind == "retrieval_only" else "mock",
        llm_model=None if kind == "retrieval_only" else "mock-deterministic",
        benchmark_sha256=VALID_SHA256,
        corpus_manifest_sha256=VALID_SHA256,
        corpus_doc_count=2,
        corpus_chunk_count=10,
        retrieval_metrics=[retrieval],
        abstention_metrics=abstention,
        citation_validity_rate=None,
        citation_page_overlap_rate=None if kind == "retrieval_only" else 1.0,
    )
    return EvaluationResult(report=report, evaluation_kind=kind)


# ---------------------------------------------------------------------------
# A. ingest
# ---------------------------------------------------------------------------


def test_ingest_uses_settings_defaults_and_prints_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path)
    captured: dict[str, Any] = {}

    def _fake_build_index(
        manifest_path: Path,
        base_dir: Path,
        index_dir: Path,
        *,
        settings: Settings | None = None,
        embedder: Any = None,
        strict: bool = False,
    ) -> IndexBuildResult:
        captured["manifest_path"] = Path(manifest_path)
        captured["base_dir"] = Path(base_dir)
        captured["index_dir"] = Path(index_dir)
        captured["strict"] = strict
        return _make_build_result(Path(index_dir))

    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    monkeypatch.setattr("regulatory_lens.cli.build_index", _fake_build_index)

    exit_code = main(["ingest"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert captured["manifest_path"] == settings.data_dir / "corpus_manifest.json"
    assert captured["base_dir"] == settings.raw_data_dir
    assert captured["index_dir"] == settings.index_dir
    assert captured["strict"] is False
    assert "2" in out
    assert "10" in out


def test_ingest_forwards_overrides_strict_and_reports_partial_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path)
    manifest_override = tmp_path / "custom_manifest.json"
    raw_override = tmp_path / "custom_raw"
    index_override = tmp_path / "custom_index"
    captured: dict[str, Any] = {}

    failure = DocumentFailure(
        doc_id="rbi_doc_bad",
        stage="verify",
        error_type="ManifestValidationError",
        message="SHA-256 mismatch",
    )

    def _fake_build_index(
        manifest_path: Path,
        base_dir: Path,
        index_dir: Path,
        *,
        settings: Settings | None = None,
        embedder: Any = None,
        strict: bool = False,
    ) -> IndexBuildResult:
        captured["manifest_path"] = Path(manifest_path)
        captured["base_dir"] = Path(base_dir)
        captured["index_dir"] = Path(index_dir)
        captured["strict"] = strict
        return _make_build_result(Path(index_dir), failures=[failure])

    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    monkeypatch.setattr("regulatory_lens.cli.build_index", _fake_build_index)

    exit_code = main(
        [
            "ingest",
            "--manifest",
            str(manifest_override),
            "--raw-dir",
            str(raw_override),
            "--index-dir",
            str(index_override),
            "--strict",
        ]
    )
    out = capsys.readouterr().out

    assert exit_code == 0
    assert captured == {
        "manifest_path": manifest_override,
        "base_dir": raw_override,
        "index_dir": index_override,
        "strict": True,
    }
    assert "rbi_doc_bad" in out
    assert "SHA-256 mismatch" in out


def test_ingest_domain_error_returns_nonzero_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)

    def _failing_build(*args: Any, **kwargs: Any) -> IndexBuildResult:
        raise ManifestValidationError("Invalid corpus manifest entry")

    monkeypatch.setattr("regulatory_lens.cli.build_index", _failing_build)

    exit_code = main(["ingest"])
    err = capsys.readouterr().err

    assert exit_code != 0
    assert "Invalid corpus manifest entry" in err
    assert "Traceback" not in err
    assert "sk-super-secret" not in err


# ---------------------------------------------------------------------------
# B. query
# ---------------------------------------------------------------------------


def test_query_with_mock_provider_prints_answer_citations_warnings_and_mock_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="mock")
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, _FakeRetriever())

    def _fake_run_query(self: Any, query: str, **kwargs: Any) -> AnswerResponse:
        return _make_answer_response(query, warnings=["Removed unverified citation: [C99]"])

    monkeypatch.setattr("regulatory_lens.pipeline.QueryPipeline.run_query", _fake_run_query)

    exit_code = main(["query", "What does KYC require?", "--mode", "hybrid"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "mock" in out.lower()
    assert "KYC applies [C1]." in out
    assert "rbi_doc_001" in out
    assert "2" in out
    assert "C99" in out


def test_query_abstention_is_clearly_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="mock")
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, _FakeRetriever(hits=[]))

    exit_code = main(["query", "What is a SEBI rule?", "--mode", "hybrid"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "abstain" in out.lower()


def test_query_json_output_round_trips_answer_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="mock")
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, _FakeRetriever())

    exit_code = main(["query", "What does KYC require?", "--mode", "hybrid", "--json"])
    out = capsys.readouterr().out

    assert exit_code == 0
    parsed = AnswerResponse.model_validate_json(out)
    assert parsed.query == "What does KYC require?"
    assert parsed.provider_name == "mock"
    assert parsed.abstained is False
    assert len(parsed.citations) == 1


@pytest.mark.parametrize("provider", ["ollama", "openai_compatible", "gemini"])
def test_query_rejects_unimplemented_providers_clearly_without_secret_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
) -> None:
    settings = _make_settings(tmp_path, llm_provider=provider)
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, _FakeRetriever())

    exit_code = main(["query", "Test question"])
    err = capsys.readouterr().err

    assert exit_code != 0
    assert provider in err.lower()
    assert "Traceback" not in err
    assert "sk-super-secret" not in err
    assert "AIzaSySuperSecret" not in err


def test_query_rejects_hybrid_rerank_clearly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="mock")
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, _FakeRetriever())

    exit_code = main(["query", "Test question", "--mode", "hybrid_rerank"])
    err = capsys.readouterr().err

    assert exit_code != 0
    assert "hybrid_rerank" in err.lower()
    assert "Traceback" not in err


# ---------------------------------------------------------------------------
# C. eval
# ---------------------------------------------------------------------------


def test_eval_retrieval_only_runs_without_llm_and_writes_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="ollama")
    retriever = _FakeRetriever()
    items = _sample_benchmark()
    result = _make_eval_result("retrieval_only")
    calls: dict[str, Any] = {}

    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, retriever)
    monkeypatch.setattr(
        "regulatory_lens.cli.load_benchmark",
        lambda path: calls.setdefault("benchmark_path", Path(path)) and items,
    )
    monkeypatch.setattr(
        "regulatory_lens.cli.compute_sha256",
        lambda path: calls.setdefault("sha_path", Path(path)) and VALID_SHA256,
    )

    def _fake_run_retrieval(
        benchmark_items: Any,
        ret: Any,
        *,
        benchmark_sha256: str,
        index_manifest: IndexManifest,
        **kwargs: Any,
    ) -> EvaluationResult:
        calls["retrieval_called"] = True
        calls["benchmark_sha256"] = benchmark_sha256
        calls["index_manifest"] = index_manifest
        return result

    def _fake_write_reports(res: EvaluationResult, reports_dir: Path) -> dict[str, Path]:
        calls["reports_dir"] = Path(reports_dir)
        return {
            "json": Path(reports_dir) / "eval_test_001.json",
            "markdown": Path(reports_dir) / "eval_test_001.md",
        }

    def _fail_full(*args: Any, **kwargs: Any) -> EvaluationResult:
        raise AssertionError("run_full_evaluation must not be called for --retrieval-only")

    monkeypatch.setattr("regulatory_lens.cli.run_retrieval_evaluation", _fake_run_retrieval)
    monkeypatch.setattr("regulatory_lens.cli.run_full_evaluation", _fail_full)
    monkeypatch.setattr("regulatory_lens.cli.write_eval_reports", _fake_write_reports)

    # Even with llm_provider="ollama", --retrieval-only must succeed without constructing an LLM.
    exit_code = main(["eval", "--retrieval-only"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert calls["retrieval_called"] is True
    assert calls["benchmark_sha256"] == VALID_SHA256
    assert calls["index_manifest"] == retriever.manifest
    assert calls["reports_dir"] == settings.reports_dir
    assert "eval_test_001" in out


def test_eval_full_uses_pipeline_and_reports_na_citation_validity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="mock")
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)
    _patch_retriever(monkeypatch, _FakeRetriever())
    monkeypatch.setattr("regulatory_lens.cli.load_benchmark", lambda path: _sample_benchmark())
    monkeypatch.setattr("regulatory_lens.cli.compute_sha256", lambda path: VALID_SHA256)

    called: dict[str, bool] = {}

    def _fake_full(*args: Any, **kwargs: Any) -> EvaluationResult:
        called["full"] = True
        return _make_eval_result("full")

    monkeypatch.setattr("regulatory_lens.cli.run_full_evaluation", _fake_full)
    monkeypatch.setattr(
        "regulatory_lens.cli.write_eval_reports",
        lambda res, reports_dir: {
            "json": Path(reports_dir) / "eval_test_001.json",
            "markdown": Path(reports_dir) / "eval_test_001.md",
            "manual_review_csv": Path(reports_dir) / "eval_test_001_manual_review.csv",
        },
    )

    exit_code = main(["eval"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert called.get("full") is True
    assert "N/A" in out


def test_eval_handles_missing_benchmark_missing_index_and_overwrite_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = _make_settings(tmp_path, llm_provider="mock")
    monkeypatch.setattr("regulatory_lens.cli.get_settings", lambda: settings)

    # 1. Missing benchmark
    monkeypatch.setattr(
        "regulatory_lens.cli.load_benchmark",
        lambda path: (_ for _ in ()).throw(FileNotFoundError(f"Benchmark not found: {path}")),
    )
    assert main(["eval", "--retrieval-only"]) != 0
    assert "not found" in capsys.readouterr().err.lower()

    # 2. Missing index
    monkeypatch.setattr("regulatory_lens.cli.load_benchmark", lambda path: _sample_benchmark())
    monkeypatch.setattr("regulatory_lens.cli.compute_sha256", lambda path: VALID_SHA256)

    class _MissingRetriever:
        @classmethod
        def from_index_dir(cls, index_dir: Path, *, embedder: Any = None, settings: Any = None):
            raise IndexNotReadyError(f"Index not found in {index_dir}")

    monkeypatch.setattr("regulatory_lens.cli.HybridRetriever", _MissingRetriever)
    assert main(["eval", "--retrieval-only"]) != 0
    assert "index not found" in capsys.readouterr().err.lower()

    # 3. Report overwrite conflict
    _patch_retriever(monkeypatch, _FakeRetriever())
    monkeypatch.setattr(
        "regulatory_lens.cli.run_retrieval_evaluation",
        lambda *args, **kwargs: _make_eval_result("retrieval_only"),
    )
    monkeypatch.setattr(
        "regulatory_lens.cli.write_eval_reports",
        lambda res, reports_dir: (_ for _ in ()).throw(
            FileExistsError("Refusing to overwrite existing evaluation report")
        ),
    )
    assert main(["eval", "--retrieval-only"]) != 0
    err = capsys.readouterr().err
    assert "overwrite" in err.lower()
    assert "Traceback" not in err


# ---------------------------------------------------------------------------
# D. CLI argument handling
# ---------------------------------------------------------------------------


def test_invalid_arguments_exit_with_code_2() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["unknown-subcommand"])
    assert exc_info.value.code == 2
