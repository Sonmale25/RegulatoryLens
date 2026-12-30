"""Batch orchestration for verifying local PDFs and extracting 1-indexed pages."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from regulatory_lens.exceptions import DocumentExtractionError, ManifestValidationError
from regulatory_lens.ingestion.checksum import verify_document_file
from regulatory_lens.ingestion.pdf_loader import extract_pdf_pages
from regulatory_lens.models import DocumentMetadata, PageRecord


class DocumentFailure(BaseModel):
    """Recorded verification or extraction failure for a single corpus document."""

    doc_id: str
    stage: Literal["verify", "extract"]
    error_type: str
    message: str


class IngestedDocument(BaseModel):
    """Successfully verified and extracted document keeping metadata paired with pages."""

    metadata: DocumentMetadata
    pages: list[PageRecord]
    low_text_page_count: int = Field(..., ge=0)


class BatchIngestionResult(BaseModel):
    """Aggregate summary and outputs from a batch ingestion run."""

    documents_total: int = Field(..., ge=0)
    documents_succeeded: int = Field(..., ge=0)
    documents_failed: int = Field(..., ge=0)
    total_page_count: int = Field(..., ge=0)
    low_text_page_count: int = Field(..., ge=0)
    documents: list[IngestedDocument]
    failures: list[DocumentFailure]


def ingest_documents(
    docs: Sequence[DocumentMetadata],
    base_dir: Path,
    min_page_chars: int = 30,
    *,
    strict: bool = False,
) -> BatchIngestionResult:
    """Verify each document's local file and extract its pages in sequence.

    Always verifies ``doc.file_path`` containment and SHA-256 checksum via
    ``verify_document_file()`` before calling ``extract_pdf_pages()``. When
    ``strict=False``, per-document verification and extraction failures are recorded
    in ``failures`` and processing continues with remaining documents. When
    ``strict=True``, ``ManifestValidationError`` propagates immediately.
    """
    ingested_docs: list[IngestedDocument] = []
    failures: list[DocumentFailure] = []
    total_page_count = 0
    total_low_text_pages = 0

    for doc in docs:
        try:
            verified_path = verify_document_file(doc, base_dir)
        except ManifestValidationError as exc:
            if strict:
                raise
            failures.append(
                DocumentFailure(
                    doc_id=doc.doc_id,
                    stage="verify",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )
            continue
        except FileNotFoundError as exc:
            failures.append(
                DocumentFailure(
                    doc_id=doc.doc_id,
                    stage="verify",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )
            continue

        try:
            pages = extract_pdf_pages(
                verified_path,
                doc_id=doc.doc_id,
                min_page_chars=min_page_chars,
            )
        except (DocumentExtractionError, FileNotFoundError) as exc:
            failures.append(
                DocumentFailure(
                    doc_id=doc.doc_id,
                    stage="extract",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )
            continue

        doc_low_text = sum(1 for page in pages if page.is_low_text)
        total_page_count += len(pages)
        total_low_text_pages += doc_low_text
        ingested_docs.append(
            IngestedDocument(
                metadata=doc,
                pages=pages,
                low_text_page_count=doc_low_text,
            )
        )

    return BatchIngestionResult(
        documents_total=len(docs),
        documents_succeeded=len(ingested_docs),
        documents_failed=len(failures),
        total_page_count=total_page_count,
        low_text_page_count=total_low_text_pages,
        documents=ingested_docs,
        failures=failures,
    )
