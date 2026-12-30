"""Offline unit tests for canonical Pydantic v2 data contracts."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from regulatory_lens.models import (
    AbstentionMetrics,
    AnswerResponse,
    BenchmarkItem,
    ChunkRecord,
    Citation,
    DocumentMetadata,
    DocumentStatus,
    EffectiveDateStatus,
    EvalRunReport,
    EvidenceBundle,
    IndexManifest,
    PageRecord,
    RetrievalHit,
    RetrievalMetrics,
    RetrievalMode,
)

VALID_SHA256 = "a" * 64


def _make_chunk() -> ChunkRecord:
    return ChunkRecord(
        chunk_id="rbi_doc_001::p0002::c000",
        doc_id="rbi_doc_001",
        title="Synthetic Test Document",
        document_type="notification",
        status=DocumentStatus.PENDING_VERIFICATION,
        page_number=2,
        chunk_index=0,
        char_start=0,
        char_end=42,
        text="Synthetic regulatory excerpt for testing.",
    )


def _make_hit() -> RetrievalHit:
    return RetrievalHit(
        citation_label="C1",
        chunk=_make_chunk(),
        dense_rank=1,
        dense_score=0.82,
        bm25_rank=2,
        bm25_score=5.4,
        rrf_score=0.0325,
        final_rank=1,
    )


def _make_bundle() -> EvidenceBundle:
    return EvidenceBundle(
        query="What is the test rule?",
        mode_requested=RetrievalMode.HYBRID,
        mode_used=RetrievalMode.HYBRID,
        hits=[_make_hit()],
        sufficient=True,
        timings_ms={"total_ms": 12.5},
    )


def test_document_metadata_valid_and_utc_normalization() -> None:
    offset_tz = timezone(timedelta(hours=5, minutes=30))
    ts = datetime(2026, 12, 23, 18, 30, 0, tzinfo=offset_tz)
    doc = DocumentMetadata(
        doc_id="rbi_doc_001",
        title="Synthetic RBI Placeholder",
        source_url="https://www.rbi.org.in/example",
        retrieved_at=ts,
        file_path="data/raw/rbi_doc_001.pdf",
        sha256=VALID_SHA256,
        page_count=5,
    )

    assert doc.regulator == "RBI"
    assert doc.status is DocumentStatus.PENDING_VERIFICATION
    assert doc.effective_date_status is EffectiveDateStatus.PENDING_VERIFICATION
    assert doc.retrieved_at is not None
    assert doc.retrieved_at.tzinfo == UTC
    assert doc.retrieved_at.hour == 13

    roundtrip = DocumentMetadata.model_validate_json(doc.model_dump_json())
    assert roundtrip == doc


def test_document_metadata_validation_errors() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            doc_id="rbi_doc_001",
            title="Bad Regulator",
            regulator="SEBI",
            source_url="https://www.rbi.org.in/example",
            file_path="data/raw/rbi_doc_001.pdf",
            sha256=VALID_SHA256,
        )

    with pytest.raises(ValidationError):
        DocumentMetadata(
            doc_id="rbi_doc_001",
            title="Naive Timestamp",
            source_url="https://www.rbi.org.in/example",
            retrieved_at=datetime(2026, 12, 23, 12, 0, 0),
            file_path="data/raw/rbi_doc_001.pdf",
            sha256=VALID_SHA256,
        )

    with pytest.raises(ValidationError):
        DocumentMetadata(
            doc_id="rbi_doc_001",
            title="Bad Hash",
            source_url="https://www.rbi.org.in/example",
            file_path="data/raw/rbi_doc_001.pdf",
            sha256="not-a-sha256",
        )


def test_page_record_validation() -> None:
    page = PageRecord(doc_id="rbi_doc_001", page_number=1, text="Hello", char_count=5)
    assert page.is_low_text is False

    with pytest.raises(ValidationError):
        PageRecord(doc_id="rbi_doc_001", page_number=0, text="Bad page", char_count=8)

    with pytest.raises(ValidationError):
        PageRecord(doc_id="rbi_doc_001", page_number=1, text="Bad count", char_count=-1)


def test_chunk_record_invariants_and_roundtrip() -> None:
    chunk = _make_chunk()
    assert ChunkRecord.model_validate_json(chunk.model_dump_json()) == chunk

    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="rbi_doc_001::p0002::c000",
            doc_id="rbi_doc_001",
            title="Bad Offsets",
            document_type="notification",
            status=DocumentStatus.ACTIVE,
            page_number=2,
            chunk_index=0,
            char_start=50,
            char_end=10,
            text="Invalid offsets",
        )

    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="rbi_doc_999::p0002::c000",
            doc_id="rbi_doc_001",
            title="Mismatched ID",
            document_type="notification",
            status=DocumentStatus.ACTIVE,
            page_number=2,
            chunk_index=0,
            char_start=0,
            char_end=10,
            text="Mismatch",
        )


def test_nested_answer_response_and_citation_roundtrip() -> None:
    bundle = _make_bundle()
    citation = Citation(
        label="C1",
        chunk_id="rbi_doc_001::p0002::c000",
        doc_id="rbi_doc_001",
        title="Synthetic Test Document",
        status=DocumentStatus.PENDING_VERIFICATION,
        page_number=2,
        excerpt="Synthetic regulatory excerpt for testing.",
        final_rank=1,
        score_summary={"dense": 0.82, "bm25": 5.4, "rrf": 0.0325, "rerank": None},
    )
    response = AnswerResponse(
        query=bundle.query,
        answer_text="Supported answer [C1].",
        abstained=False,
        citations=[citation],
        evidence=bundle,
        provider_name="mock",
        model_name="mock-v1",
        timings_ms={"total_ms": 20.0},
    )

    loaded = AnswerResponse.model_validate_json(response.model_dump_json())
    assert loaded == response
    assert loaded.evidence.hits[0].chunk.page_number == 2


def test_retrieval_hit_rejects_invalid_rank() -> None:
    with pytest.raises(ValidationError):
        RetrievalHit(chunk=_make_chunk(), final_rank=0)


def test_benchmark_item_validation() -> None:
    answerable = BenchmarkItem(
        question_id="q001",
        category="factual_single",
        question="What does page 2 state?",
        expected_answerable=True,
        gold_doc_ids=["rbi_doc_001"],
        gold_page_refs=["rbi_doc_001::p0002"],
        verified_by="tester",
        verified_at=date(2026, 12, 23),
    )
    assert answerable.expected_answerable is True

    unanswerable = BenchmarkItem(
        question_id="q002",
        category="out_of_scope",
        question="What is a SEBI rule?",
        expected_answerable=False,
    )
    assert unanswerable.gold_page_refs == []

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q003",
            category="out_of_scope",
            question="Should have no gold refs.",
            expected_answerable=False,
            gold_doc_ids=["rbi_doc_001"],
        )

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q004",
            category="factual_single",
            question="Page ref doc mismatch.",
            expected_answerable=True,
            gold_doc_ids=["rbi_doc_001"],
            gold_page_refs=["rbi_doc_002::p0001"],
        )

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="bad_id",
            category="factual_single",
            question="Invalid question id.",
            expected_answerable=True,
            gold_doc_ids=["rbi_doc_001"],
            gold_page_refs=["rbi_doc_001::p0001"],
        )


def test_retrieval_metrics_and_eval_run_report() -> None:
    metrics = RetrievalMetrics(
        mode=RetrievalMode.HYBRID,
        k=5,
        hit_rate_at_k=1.0,
        recall_at_k=0.75,
        precision_at_k=0.4,
        mrr=0.5,
        avg_latency_ms=12.0,
        p95_latency_ms=25.0,
        num_queries=10,
    )
    report = EvalRunReport(
        run_id="run_001",
        created_at=datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC),
        embedding_model="placeholder-model",
        benchmark_sha256=VALID_SHA256,
        corpus_manifest_sha256=VALID_SHA256,
        corpus_doc_count=2,
        corpus_chunk_count=10,
        retrieval_metrics=[metrics],
        abstention_metrics=AbstentionMetrics(tp_abstained_unanswerable=2),
        citation_validity_rate=1.0,
        citation_page_overlap_rate=0.8,
    )
    assert EvalRunReport.model_validate_json(report.model_dump_json()) == report

    with pytest.raises(ValidationError):
        RetrievalMetrics(
            mode=RetrievalMode.DENSE,
            k=5,
            hit_rate_at_k=1.2,
            recall_at_k=0.5,
            precision_at_k=0.5,
            mrr=0.5,
            avg_latency_ms=1.0,
            p95_latency_ms=2.0,
            num_queries=1,
        )

    with pytest.raises(ValidationError):
        EvalRunReport(
            run_id="run_naive",
            created_at=datetime(2026, 12, 23, 12, 0, 0),
            embedding_model="placeholder-model",
            benchmark_sha256=VALID_SHA256,
            corpus_manifest_sha256=VALID_SHA256,
            corpus_doc_count=2,
            corpus_chunk_count=10,
            retrieval_metrics=[metrics],
        )


def test_chunk_record_chunk_id_edge_cases() -> None:
    base = {
        "doc_id": "rbi_doc_001",
        "title": "Synthetic Test Document",
        "document_type": "notification",
        "status": DocumentStatus.ACTIVE,
        "page_number": 2,
        "chunk_index": 3,
        "char_start": 0,
        "char_end": 10,
        "text": "Sample text",
    }

    with pytest.raises(ValidationError):
        ChunkRecord(chunk_id="bad-format", **base)

    with pytest.raises(ValidationError):
        ChunkRecord(chunk_id="rbi_doc_001::p0001::c003", **base)

    with pytest.raises(ValidationError):
        ChunkRecord(chunk_id="rbi_doc_001::p0002::c000", **base)


def test_benchmark_item_edge_cases() -> None:
    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q010",
            category="factual_single",
            question="Missing gold_doc_ids.",
            expected_answerable=True,
            gold_doc_ids=[],
            gold_page_refs=["rbi_doc_001::p0001"],
        )

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q011",
            category="factual_single",
            question="Missing gold_page_refs.",
            expected_answerable=True,
            gold_doc_ids=["rbi_doc_001"],
            gold_page_refs=[],
        )

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q012",
            category="factual_single",
            question="Page zero reference.",
            expected_answerable=True,
            gold_doc_ids=["rbi_doc_001"],
            gold_page_refs=["rbi_doc_001::p0000"],
        )

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q013",
            category="factual_single",
            question="Malformed page reference.",
            expected_answerable=True,
            gold_doc_ids=["rbi_doc_001"],
            gold_page_refs=["rbi_doc_001:page1"],
        )

    with pytest.raises(ValidationError):
        BenchmarkItem(
            question_id="q014",
            category="unknown_category",  # type: ignore[arg-type]
            question="Invalid category.",
            expected_answerable=False,
        )


def test_missing_required_fields_raise_validation_error() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            doc_id="rbi_doc_001",
            source_url="https://www.rbi.org.in/example",
            file_path="data/raw/rbi_doc_001.pdf",
            sha256=VALID_SHA256,
        )  # missing title

    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="rbi_doc_001::p0001::c000",
            doc_id="rbi_doc_001",
            title="Missing Status",
            document_type="notification",
            page_number=1,
            chunk_index=0,
            char_start=0,
            char_end=10,
            text="Sample",
        )  # missing status

    with pytest.raises(ValidationError):
        AnswerResponse(
            query="Question?",
            answer_text="Answer.",
            abstained=False,
            provider_name="mock",
            model_name="mock-v1",
        )  # missing evidence

    with pytest.raises(ValidationError):
        EvalRunReport(
            run_id="run_missing",
            embedding_model="placeholder-model",
            benchmark_sha256=VALID_SHA256,
            corpus_manifest_sha256=VALID_SHA256,
            corpus_doc_count=1,
            corpus_chunk_count=1,
            retrieval_metrics=[],
        )  # missing created_at


@pytest.mark.parametrize(
    "field_name",
    [
        "tp_abstained_unanswerable",
        "fn_answered_unanswerable",
        "tn_answered_answerable",
        "fp_abstained_answerable",
    ],
)
def test_abstention_metrics_reject_negative_counts(field_name: str) -> None:
    with pytest.raises(ValidationError):
        AbstentionMetrics(**{field_name: -1})


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("citation_validity_rate", -0.01),
        ("citation_validity_rate", 1.01),
        ("citation_page_overlap_rate", -0.1),
        ("citation_page_overlap_rate", 1.5),
    ],
)
def test_eval_run_report_rejects_out_of_range_citation_rates(field_name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        EvalRunReport(
            run_id="run_bad_rate",
            created_at=datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC),
            embedding_model="placeholder-model",
            benchmark_sha256=VALID_SHA256,
            corpus_manifest_sha256=VALID_SHA256,
            corpus_doc_count=1,
            corpus_chunk_count=1,
            retrieval_metrics=[],
            **{field_name: value},
        )


def test_eval_run_report_normalizes_non_utc_timestamp() -> None:
    offset_tz = timezone(timedelta(hours=-4))
    created = datetime(2026, 12, 23, 8, 15, 0, tzinfo=offset_tz)
    report = EvalRunReport(
        run_id="run_tz",
        created_at=created,
        embedding_model="placeholder-model",
        benchmark_sha256=VALID_SHA256,
        corpus_manifest_sha256=VALID_SHA256,
        corpus_doc_count=1,
        corpus_chunk_count=1,
        retrieval_metrics=[],
    )
    assert report.created_at.tzinfo == UTC
    assert report.created_at.hour == 12
    assert report.created_at.minute == 15


def _make_index_manifest(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "built_at": datetime(2026, 12, 27, 10, 0, 0, tzinfo=UTC),
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": 384,
        "chunk_size": 1000,
        "chunk_overlap": 180,
        "doc_count": 3,
        "chunk_count": 42,
        "corpus_manifest_sha256": VALID_SHA256,
    }
    data.update(overrides)
    return data


def test_index_manifest_valid_defaults_and_json_roundtrip() -> None:
    manifest = IndexManifest(**_make_index_manifest())

    assert manifest.schema_version == "1.0"
    assert manifest.normalized is True
    assert manifest.skipped_low_text_pages == 0
    assert manifest.embedding_model == "BAAI/bge-small-en-v1.5"
    assert manifest.embedding_dim == 384
    assert manifest.chunk_size == 1000
    assert manifest.chunk_overlap == 180
    assert manifest.doc_count == 3
    assert manifest.chunk_count == 42
    assert manifest.corpus_manifest_sha256 == VALID_SHA256
    assert manifest.built_at.tzinfo == UTC

    roundtrip = IndexManifest.model_validate_json(manifest.model_dump_json())
    assert roundtrip == manifest
    assert roundtrip.built_at.tzinfo == UTC


def test_index_manifest_timestamp_timezone_handling() -> None:
    offset_tz = timezone(timedelta(hours=5, minutes=30))
    built_local = datetime(2026, 12, 27, 15, 30, 0, tzinfo=offset_tz)
    manifest = IndexManifest(**_make_index_manifest(built_at=built_local))

    assert manifest.built_at.tzinfo == UTC
    assert manifest.built_at.hour == 10
    assert manifest.built_at.minute == 0

    with pytest.raises(ValidationError):
        IndexManifest(**_make_index_manifest(built_at=datetime(2026, 12, 27, 10, 0, 0)))


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("embedding_dim", 0),
        ("embedding_dim", -1),
        ("chunk_size", 99),
        ("chunk_size", 0),
        ("chunk_overlap", -1),
        ("chunk_overlap", 1000),
        ("chunk_overlap", 1200),
        ("doc_count", -1),
        ("chunk_count", -1),
        ("skipped_low_text_pages", -1),
        ("embedding_model", ""),
    ],
)
def test_index_manifest_numeric_and_model_validation(field_name: str, bad_value: object) -> None:
    with pytest.raises(ValidationError):
        IndexManifest(**_make_index_manifest(**{field_name: bad_value}))


@pytest.mark.parametrize("bad_sha", ["", "abc123", "z" * 64, "a" * 63, "a" * 65])
def test_index_manifest_rejects_invalid_corpus_sha256(bad_sha: str) -> None:
    with pytest.raises(ValidationError):
        IndexManifest(**_make_index_manifest(corpus_manifest_sha256=bad_sha))


@pytest.mark.parametrize(
    "missing_field",
    [
        "built_at",
        "embedding_model",
        "embedding_dim",
        "chunk_size",
        "chunk_overlap",
        "doc_count",
        "chunk_count",
        "corpus_manifest_sha256",
    ],
)
def test_index_manifest_rejects_missing_required_fields(missing_field: str) -> None:
    payload = _make_index_manifest()
    del payload[missing_field]
    with pytest.raises(ValidationError):
        IndexManifest(**payload)


def test_index_manifest_boundary_values() -> None:
    manifest = IndexManifest(
        **_make_index_manifest(
            chunk_size=100,
            chunk_overlap=0,
            doc_count=0,
            chunk_count=0,
            skipped_low_text_pages=0,
        )
    )
    assert manifest.chunk_size == 100
    assert manifest.chunk_overlap == 0
    assert manifest.doc_count == 0
    assert manifest.chunk_count == 0
