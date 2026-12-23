"""Offline unit tests for local file resolution and SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from regulatory_lens.exceptions import ManifestValidationError
from regulatory_lens.ingestion.checksum import compute_sha256, verify_document_file
from regulatory_lens.models import DocumentMetadata, DocumentStatus


def _make_doc(
    file_path: str,
    sha256: str,
    doc_id: str = "rbi_doc_001",
) -> DocumentMetadata:
    return DocumentMetadata(
        doc_id=doc_id,
        title="Synthetic Test Document",
        status=DocumentStatus.PENDING_VERIFICATION,
        source_url="https://www.rbi.org.in/example",
        file_path=file_path,
        sha256=sha256,
    )


def test_verify_document_file_matching_digest(tmp_path: Path) -> None:
    content = b"%PDF-1.4 synthetic regulatory content"
    pdf_path = tmp_path / "rbi_doc_001.pdf"
    pdf_path.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()

    doc = _make_doc("rbi_doc_001.pdf", expected)
    resolved = verify_document_file(doc, tmp_path)

    assert resolved == pdf_path.resolve()


def test_verify_document_file_uppercase_expected_digest(tmp_path: Path) -> None:
    content = b"uppercase hash test"
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(content)
    expected_upper = hashlib.sha256(content).hexdigest().upper()

    doc = _make_doc("doc.pdf", expected_upper)
    assert verify_document_file(doc, tmp_path) == pdf_path.resolve()


def test_verify_document_file_mismatched_digest(tmp_path: Path) -> None:
    content = b"actual content"
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(content)
    actual = hashlib.sha256(content).hexdigest()
    expected = "0" * 64

    doc = _make_doc("doc.pdf", expected, doc_id="rbi_doc_007")
    with pytest.raises(ManifestValidationError) as exc_info:
        verify_document_file(doc, tmp_path)

    message = str(exc_info.value)
    assert "rbi_doc_007" in message
    assert expected in message
    assert actual in message


def test_verify_document_file_missing_file(tmp_path: Path) -> None:
    doc = _make_doc("missing.pdf", "a" * 64)
    with pytest.raises(FileNotFoundError, match="rbi_doc_001"):
        verify_document_file(doc, tmp_path)


def test_verify_document_file_directory_path(tmp_path: Path) -> None:
    subdir = tmp_path / "folder"
    subdir.mkdir()
    doc = _make_doc("folder", "a" * 64)
    with pytest.raises(ManifestValidationError, match="not a regular file"):
        verify_document_file(doc, tmp_path)


def test_verify_document_file_rejects_traversal(tmp_path: Path) -> None:
    base_dir = tmp_path / "raw"
    base_dir.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"secret")
    digest = hashlib.sha256(b"secret").hexdigest()

    doc = _make_doc("../outside.pdf", digest)
    with pytest.raises(ManifestValidationError, match="path traversal"):
        verify_document_file(doc, base_dir)


def test_verify_document_file_rejects_absolute_path_outside_base(tmp_path: Path) -> None:
    base_dir = tmp_path / "raw"
    base_dir.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"outside")
    digest = hashlib.sha256(b"outside").hexdigest()

    doc = _make_doc(str(outside.resolve()), digest)
    with pytest.raises(ManifestValidationError, match="absolute file_path"):
        verify_document_file(doc, base_dir)


def test_verify_document_file_nested_valid_subdirectory(tmp_path: Path) -> None:
    nested_dir = tmp_path / "2025" / "directions"
    nested_dir.mkdir(parents=True)
    pdf_path = nested_dir / "doc.pdf"
    content = b"nested file content"
    pdf_path.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()

    doc = _make_doc("2025/directions/doc.pdf", digest)
    assert verify_document_file(doc, tmp_path) == pdf_path.resolve()


def test_compute_sha256_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    expected_empty = hashlib.sha256(b"").hexdigest()
    assert compute_sha256(empty) == expected_empty


def test_compute_sha256_large_file_incremental(tmp_path: Path) -> None:
    # Larger than the 64 KiB read chunk size to exercise multiple loop iterations.
    block = b"RBI-SYNTHETIC-BLOCK-" * 5000  # 100,000 bytes
    large_file = tmp_path / "large.pdf"
    expected_hasher = hashlib.sha256()
    with large_file.open("wb") as handle:
        for _ in range(3):
            handle.write(block)
            expected_hasher.update(block)

    assert compute_sha256(large_file) == expected_hasher.hexdigest()


def test_verify_document_file_rejects_symlink_escape(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    external_dir = tmp_path / "external"
    base_dir.mkdir()
    external_dir.mkdir()

    external_file = external_dir / "outside.pdf"
    content = b"%PDF-1.4 outside target"
    external_file.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()

    link_path = base_dir / "escape.pdf"
    try:
        link_path.symlink_to(external_file)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation unavailable in this environment: {exc}")

    doc = _make_doc("escape.pdf", digest)
    with pytest.raises(ManifestValidationError, match="resolves outside base_dir"):
        verify_document_file(doc, base_dir)
