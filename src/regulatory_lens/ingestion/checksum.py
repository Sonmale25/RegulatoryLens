"""Local file resolution and SHA-256 integrity verification for corpus PDFs."""

from __future__ import annotations

import hashlib
from pathlib import Path

from regulatory_lens.exceptions import ManifestValidationError
from regulatory_lens.models import DocumentMetadata

_READ_CHUNK_SIZE = 65_536


def compute_sha256(file_path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of a local file incrementally.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ManifestValidationError: If ``file_path`` is not a regular file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ManifestValidationError(f"Path is not a regular file: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_READ_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_document_file(doc: DocumentMetadata, base_dir: Path) -> Path:
    """Resolve ``doc.file_path`` under ``base_dir`` and verify its SHA-256 checksum.

    Rejects absolute paths, path traversal attempts, paths escaping ``base_dir``,
    missing files, non-file paths, and SHA-256 mismatches. Returns the resolved
    file path only when verification succeeds.

    Raises:
        FileNotFoundError: If the resolved file does not exist.
        ManifestValidationError: On invalid path, traversal, non-file path, or
            checksum mismatch.
    """
    raw_path = Path(doc.file_path)
    if raw_path.is_absolute():
        raise ManifestValidationError(
            f"Document {doc.doc_id!r}: absolute file_path is not allowed: {doc.file_path!r}"
        )
    if ".." in raw_path.parts:
        raise ManifestValidationError(
            f"Document {doc.doc_id!r}: path traversal is not allowed: {doc.file_path!r}"
        )

    resolved_base = Path(base_dir).resolve()
    resolved_file = (resolved_base / raw_path).resolve()

    if not resolved_file.is_relative_to(resolved_base):
        raise ManifestValidationError(
            f"Document {doc.doc_id!r}: file_path resolves outside base_dir: {doc.file_path!r}"
        )
    if not resolved_file.exists():
        raise FileNotFoundError(f"Document {doc.doc_id!r}: file not found: {resolved_file}")
    if not resolved_file.is_file():
        raise ManifestValidationError(
            f"Document {doc.doc_id!r}: path is not a regular file: {resolved_file}"
        )

    actual_sha256 = compute_sha256(resolved_file)
    expected_sha256 = doc.sha256.lower()
    if actual_sha256 != expected_sha256:
        raise ManifestValidationError(
            f"Document {doc.doc_id!r}: SHA-256 mismatch "
            f"(expected {expected_sha256}, actual {actual_sha256})"
        )

    return resolved_file
