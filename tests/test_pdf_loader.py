"""Offline test-first unit tests for single-PDF page-preserving extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from regulatory_lens.exceptions import DocumentExtractionError
from regulatory_lens.ingestion.pdf_loader import extract_pdf_pages
from regulatory_lens.models import PageRecord


def _create_pdf(
    pdf_path: Path,
    pages: list[str],
    *,
    user_pw: str | None = None,
    owner_pw: str | None = None,
) -> Path:
    """Create a synthetic PDF with one text block per page using PyMuPDF."""
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text(pymupdf.Point(72, 72), text, fontsize=11)
        if user_pw is not None or owner_pw is not None:
            doc.save(
                str(pdf_path),
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=user_pw or "",
                owner_pw=owner_pw or user_pw or "",
            )
        else:
            doc.save(str(pdf_path))
    finally:
        doc.close()
    return pdf_path


def test_extract_pdf_pages_multipage_preserves_provenance(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "multipage.pdf",
        [
            "Page one contains sufficient regulatory text for extraction.",
            "Page two contains another complete sentence about compliance rules.",
            "Page three concludes the synthetic RBI test document cleanly.",
        ],
    )

    records = extract_pdf_pages(pdf_path, doc_id="rbi_doc_001")

    assert len(records) == 3
    assert all(isinstance(rec, PageRecord) for rec in records)
    assert [rec.page_number for rec in records] == [1, 2, 3]
    assert all(rec.doc_id == "rbi_doc_001" for rec in records)
    assert all(rec.char_count == len(rec.text) for rec in records)
    assert all(rec.is_low_text is False for rec in records)
    assert "Page one" in records[0].text
    assert "Page two" in records[1].text
    assert "Page three" in records[2].text


def test_extract_pdf_pages_flags_blank_and_low_text_pages(tmp_path: Path) -> None:
    pdf_path = _create_pdf(
        tmp_path / "mixed.pdf",
        [
            "",
            "Short note",
            "This page clearly exceeds the default thirty-character minimum threshold.",
        ],
    )

    records = extract_pdf_pages(pdf_path, doc_id="rbi_doc_002", min_page_chars=30)

    assert len(records) == 3
    assert [rec.page_number for rec in records] == [1, 2, 3]
    assert records[0].is_low_text is True
    assert records[0].char_count == len(records[0].text) == 0
    assert records[1].is_low_text is True
    assert records[1].char_count == len(records[1].text) < 30
    assert records[2].is_low_text is False
    assert records[2].char_count == len(records[2].text) >= 30


def test_extract_pdf_pages_threshold_boundary(tmp_path: Path) -> None:
    # Exact character payload without trailing spaces/newlines after normalization.
    exact_text = "A" * 25
    pdf_path = _create_pdf(tmp_path / "boundary.pdf", [exact_text])

    at_threshold = extract_pdf_pages(pdf_path, doc_id="rbi_doc_003", min_page_chars=25)
    assert len(at_threshold) == 1
    assert at_threshold[0].char_count == 25
    assert at_threshold[0].is_low_text is False

    above_threshold = extract_pdf_pages(pdf_path, doc_id="rbi_doc_003", min_page_chars=26)
    assert len(above_threshold) == 1
    assert above_threshold[0].char_count == 25
    assert above_threshold[0].is_low_text is True


def test_extract_pdf_pages_normalizes_whitespace_and_preserves_references(tmp_path: Path) -> None:
    raw_text = (
        "1. Heading   \n- Bullet item RBI/2023-24/53   \n\n\n\nSection 45-IA applies cleanly.   "
    )
    pdf_path = _create_pdf(tmp_path / "normalized.pdf", [raw_text])

    records = extract_pdf_pages(pdf_path, doc_id="rbi_doc_004", min_page_chars=10)

    assert len(records) == 1
    text = records[0].text
    assert records[0].char_count == len(text)
    assert "\n\n\n" not in text
    assert all(not line.endswith(" ") for line in text.splitlines())
    assert "1. Heading" in text
    assert "- Bullet item RBI/2023-24/53" in text
    assert "Section 45-IA applies cleanly." in text


def test_extract_pdf_pages_corrupt_file_raises_extraction_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"not a valid pdf document at all")

    with pytest.raises(DocumentExtractionError, match="rbi_doc_005"):
        extract_pdf_pages(corrupt_path, doc_id="rbi_doc_005")


def test_extract_pdf_pages_encrypted_pdf_raises_extraction_error(tmp_path: Path) -> None:
    encrypted_path = _create_pdf(
        tmp_path / "encrypted.pdf",
        ["Confidential synthetic text that requires a password."],
        user_pw="secret-user",
        owner_pw="secret-owner",
    )

    with pytest.raises(DocumentExtractionError, match="rbi_doc_006"):
        extract_pdf_pages(encrypted_path, doc_id="rbi_doc_006")


def test_extract_pdf_pages_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(missing_path, doc_id="rbi_doc_007")
