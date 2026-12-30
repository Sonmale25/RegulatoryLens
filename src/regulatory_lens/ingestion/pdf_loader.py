"""Page-preserving PDF text extraction using PyMuPDF."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from regulatory_lens.exceptions import DocumentExtractionError
from regulatory_lens.models import PageRecord

_TRAILING_HORIZONTAL_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def _normalize_page_text(raw_text: str) -> str:
    """Apply light whitespace normalization without altering regulatory tokens."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_HORIZONTAL_WS_RE.sub("", text)
    text = _EXCESS_NEWLINES_RE.sub("\n\n", text)
    return text.strip("\n")


def extract_pdf_pages(
    pdf_path: Path,
    doc_id: str,
    min_page_chars: int = 30,
) -> list[PageRecord]:
    """Extract text from a single PDF one 1-indexed page at a time.

    Low-text pages (``char_count < min_page_chars``) are retained with
    ``is_low_text=True`` so downstream chunking can filter and report them.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        DocumentExtractionError: If the file cannot be opened as a readable PDF,
            is corrupt, or requires a password to access.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found for document {doc_id!r}: {path}")
    if not path.is_file():
        raise DocumentExtractionError(
            f"Document {doc_id!r}: PDF path is not a regular file: {path}"
        )

    try:
        with pymupdf.open(str(path)) as pdf_doc:
            if pdf_doc.needs_pass:
                raise DocumentExtractionError(
                    f"Document {doc_id!r}: PDF is password-protected "
                    f"and cannot be extracted: {path}"
                )

            records: list[PageRecord] = []
            for zero_idx, page in enumerate(pdf_doc):
                raw_text = page.get_text("text")
                normalized = _normalize_page_text(raw_text)
                char_count = len(normalized)
                records.append(
                    PageRecord(
                        doc_id=doc_id,
                        page_number=zero_idx + 1,
                        text=normalized,
                        char_count=char_count,
                        is_low_text=char_count < min_page_chars,
                    )
                )
    except DocumentExtractionError:
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise DocumentExtractionError(
            f"Document {doc_id!r}: failed to extract PDF text from {path}: {exc}"
        ) from exc

    return records
