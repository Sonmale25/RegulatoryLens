"""Offline test-first unit tests for batch document ingestion orchestration."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from regulatory_lens.exceptions import ManifestValidationError
from regulatory_lens.ingestion import batch as batch_module
from regulatory_lens.ingestion.batch import (
    BatchIngestionResult,
    DocumentFailure,
    IngestedDocument,
    ingest_documents,
)
from regulatory_lens.ingestion.checksum import compute_sha256
from regulatory_lens.models import DocumentMetadata, DocumentStatus


def _create_pdf(
    pdf_path: Path,
    pages: list[str],
    *,
    user_pw: str | None = None,
) -> Path:
    """Create a synthetic PDF inside ``tmp_path`` using PyMuPDF."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text(pymupdf.Point(72, 72), text, fontsize=11)
        if user_pw is not None:
            doc.save(
                str(pdf_path),
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=user_pw,
                owner_pw=user_pw,
            )
        else:
            doc.save(str(pdf_path))
    finally:
        doc.close()
    return pdf_path


def _make_metadata(
    doc_id: str,
    file_path: str,
    sha256: str,
    *,
    title: str | None = None,
) -> DocumentMetadata:
    return DocumentMetadata(
        doc_id=doc_id,
        title=title or f"Synthetic Document {doc_id}",
        status=DocumentStatus.PENDING_VERIFICATION,
        source_url="https://www.rbi.org.in/example",
        file_path=file_path,
        sha256=sha256,
    )


def test_ingest_documents_empty_input(tmp_path: Path) -> None:
    result = ingest_documents([], base_dir=tmp_path)

    assert isinstance(result, BatchIngestionResult)
    assert result.documents_total == 0
    assert result.documents_succeeded == 0
    assert result.documents_failed == 0
    assert result.total_page_count == 0
    assert result.low_text_page_count == 0
    assert result.documents == []
    assert result.failures == []


def test_ingest_documents_multiple_valid_pdfs(tmp_path: Path) -> None:
    pdf_one = _create_pdf(
        tmp_path / "data" / "raw" / "rbi_doc_001.pdf",
        [
            "First document page one has plenty of synthetic regulatory text.",
            "Short",
        ],
    )
    pdf_two = _create_pdf(
        tmp_path / "data" / "raw" / "rbi_doc_002.pdf",
        [
            "Second document page one has sufficient regulatory content here.",
            "Second document page two also has sufficient regulatory content.",
        ],
    )

    doc_one = _make_metadata("rbi_doc_001", "data/raw/rbi_doc_001.pdf", compute_sha256(pdf_one))
    doc_two = _make_metadata("rbi_doc_002", "data/raw/rbi_doc_002.pdf", compute_sha256(pdf_two))

    result = ingest_documents([doc_one, doc_two], base_dir=tmp_path, min_page_chars=30)

    assert result.documents_total == 2
    assert result.documents_succeeded == 2
    assert result.documents_failed == 0
    assert result.total_page_count == 4
    assert result.low_text_page_count == 1
    assert result.failures == []

    assert len(result.documents) == 2
    first, second = result.documents
    assert isinstance(first, IngestedDocument)
    assert first.metadata == doc_one
    assert [p.page_number for p in first.pages] == [1, 2]
    assert first.pages[1].is_low_text is True
    assert first.low_text_page_count == 1
    assert all(p.doc_id == "rbi_doc_001" for p in first.pages)

    assert second.metadata == doc_two
    assert [p.page_number for p in second.pages] == [1, 2]
    assert second.low_text_page_count == 0
    assert all(p.doc_id == "rbi_doc_002" for p in second.pages)


def test_ingest_documents_checksum_mismatch_skips_extraction_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_pdf = _create_pdf(
        tmp_path / "bad.pdf",
        ["This PDF has a mismatched checksum and must never be extracted."],
    )
    good_pdf = _create_pdf(
        tmp_path / "good.pdf",
        ["This valid PDF must still be extracted cleanly after the failure."],
    )

    bad_doc = _make_metadata("rbi_bad_001", "bad.pdf", "0" * 64)
    good_doc = _make_metadata("rbi_good_001", "good.pdf", compute_sha256(good_pdf))

    extracted_ids: list[str] = []
    real_extract = batch_module.extract_pdf_pages

    def spy_extract(pdf_path: Path, doc_id: str, min_page_chars: int = 30) -> list[object]:
        extracted_ids.append(doc_id)
        return real_extract(pdf_path, doc_id=doc_id, min_page_chars=min_page_chars)

    monkeypatch.setattr(batch_module, "extract_pdf_pages", spy_extract)

    result = ingest_documents([bad_doc, good_doc], base_dir=tmp_path)

    assert bad_pdf.exists()
    assert extracted_ids == ["rbi_good_001"]
    assert result.documents_total == 2
    assert result.documents_succeeded == 1
    assert result.documents_failed == 1
    assert len(result.documents) == 1
    assert result.documents[0].metadata == good_doc

    assert len(result.failures) == 1
    failure = result.failures[0]
    assert isinstance(failure, DocumentFailure)
    assert failure.doc_id == "rbi_bad_001"
    assert failure.stage == "verify"
    assert failure.error_type == "ManifestValidationError"
    assert "SHA-256" in failure.message


def test_ingest_documents_strict_raises_on_checksum_mismatch(tmp_path: Path) -> None:
    bad_pdf = _create_pdf(
        tmp_path / "bad.pdf",
        ["Strict mode must raise immediately on checksum mismatch."],
    )
    bad_doc = _make_metadata("rbi_bad_strict", "bad.pdf", "f" * 64)

    assert bad_pdf.exists()
    with pytest.raises(ManifestValidationError, match="rbi_bad_strict"):
        ingest_documents([bad_doc], base_dir=tmp_path, strict=True)


def test_ingest_documents_missing_pdf_recorded_as_verify_failure(tmp_path: Path) -> None:
    good_pdf = _create_pdf(
        tmp_path / "good.pdf",
        ["Valid PDF present alongside a missing manifest entry."],
    )
    missing_doc = _make_metadata("rbi_missing_001", "missing.pdf", "a" * 64)
    good_doc = _make_metadata("rbi_good_002", "good.pdf", compute_sha256(good_pdf))

    result = ingest_documents([missing_doc, good_doc], base_dir=tmp_path)

    assert result.documents_total == 2
    assert result.documents_succeeded == 1
    assert result.documents_failed == 1
    assert len(result.failures) == 1
    assert result.failures[0].doc_id == "rbi_missing_001"
    assert result.failures[0].stage == "verify"
    assert result.failures[0].error_type == "FileNotFoundError"
    assert result.documents[0].metadata == good_doc


def test_ingest_documents_corrupt_and_encrypted_pdfs_continue_batch(tmp_path: Path) -> None:
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"corrupted non-pdf payload")
    encrypted_pdf = _create_pdf(
        tmp_path / "encrypted.pdf",
        ["Protected content requiring password."],
        user_pw="secret",
    )
    good_pdf = _create_pdf(
        tmp_path / "good.pdf",
        ["Readable valid synthetic RBI document page for batch test."],
    )

    corrupt_doc = _make_metadata("rbi_corrupt_001", "corrupt.pdf", compute_sha256(corrupt_pdf))
    encrypted_doc = _make_metadata(
        "rbi_encrypted_001", "encrypted.pdf", compute_sha256(encrypted_pdf)
    )
    good_doc = _make_metadata("rbi_good_003", "good.pdf", compute_sha256(good_pdf))

    result = ingest_documents([corrupt_doc, encrypted_doc, good_doc], base_dir=tmp_path)

    assert result.documents_total == 3
    assert result.documents_succeeded == 1
    assert result.documents_failed == 2
    assert result.documents[0].metadata == good_doc

    failures_by_id = {f.doc_id: f for f in result.failures}
    assert set(failures_by_id) == {"rbi_corrupt_001", "rbi_encrypted_001"}
    assert failures_by_id["rbi_corrupt_001"].stage == "extract"
    assert failures_by_id["rbi_corrupt_001"].error_type == "DocumentExtractionError"
    assert failures_by_id["rbi_encrypted_001"].stage == "extract"
    assert failures_by_id["rbi_encrypted_001"].error_type == "DocumentExtractionError"


def test_ingest_documents_custom_min_page_chars_propagates(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "threshold.pdf", ["A" * 20, "B" * 25])
    doc = _make_metadata("rbi_threshold_001", "threshold.pdf", compute_sha256(pdf_path))

    result = ingest_documents([doc], base_dir=tmp_path, min_page_chars=25)

    assert result.documents_succeeded == 1
    assert result.total_page_count == 2
    assert result.low_text_page_count == 1
    ingested = result.documents[0]
    assert len(ingested.pages) == 2
    assert ingested.pages[0].is_low_text is True
    assert ingested.pages[1].is_low_text is False
    assert ingested.low_text_page_count == 1


def test_ingest_documents_rejects_path_escape_outside_base_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    outside_pdf = _create_pdf(tmp_path / "outside.pdf", ["Outside base_dir content."])
    doc = _make_metadata("rbi_escape_001", "../outside.pdf", compute_sha256(outside_pdf))

    called = False

    def spy_extract(pdf_path: Path, doc_id: str, min_page_chars: int = 30) -> list[object]:
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(batch_module, "extract_pdf_pages", spy_extract)

    result = ingest_documents([doc], base_dir=base_dir)

    assert called is False
    assert result.documents_succeeded == 0
    assert result.documents_failed == 1
    assert result.failures[0].doc_id == "rbi_escape_001"
    assert result.failures[0].stage == "verify"
    assert result.failures[0].error_type == "ManifestValidationError"
