"""Deterministic page-scoped overlapping chunker preserving exact source offsets."""

from __future__ import annotations

import re
from collections.abc import Sequence

from regulatory_lens.models import ChunkRecord, DocumentMetadata, PageRecord

_PARAGRAPH_BOUNDARY_RE = re.compile(r"\n\n")
_LINE_BOUNDARY_RE = re.compile(r"\n")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?](?=\s|$)")
_WHITESPACE_BOUNDARY_RE = re.compile(r"\s+")

_BOUNDARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    _PARAGRAPH_BOUNDARY_RE,
    _LINE_BOUNDARY_RE,
    _SENTENCE_BOUNDARY_RE,
    _WHITESPACE_BOUNDARY_RE,
)


def _validate_parameters(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk sizing and overlap constraints."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
        )


def _find_split_end(text: str, start: int, max_end: int, min_end: int) -> int:
    """Select the rightmost preferred split boundary in ``(min_end, max_end]``.

    Tries boundaries in strict priority order: paragraph (``\\n\\n``), line
    (``\\n``), sentence punctuation, whitespace, then hard character boundary
    at ``max_end``. Requiring ``end > min_end`` guarantees forward progress and
    prevents overlap from stalling or moving backwards.
    """
    window = text[start:max_end]
    for pattern in _BOUNDARY_PATTERNS:
        best_end: int | None = None
        for match in pattern.finditer(window):
            candidate = start + match.end()
            if min_end < candidate <= max_end:
                best_end = candidate
        if best_end is not None:
            return best_end
    return max_end


def _compute_page_spans(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int]]:
    """Compute ordered ``(char_start, char_end)`` spans covering ``text``."""
    text_len = len(text)
    spans: list[tuple[int, int]] = []
    start = 0
    prev_end = 0

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        if max_end == text_len:
            spans.append((start, text_len))
            break

        # Ensure the split advances beyond both overlap backstep and previous end.
        min_end = max(start + chunk_overlap, prev_end)
        end = _find_split_end(text, start, max_end, min_end)
        spans.append((start, end))
        prev_end = end

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return spans


def chunk_document(
    metadata: DocumentMetadata,
    pages: Sequence[PageRecord],
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
) -> list[ChunkRecord]:
    """Split a document's eligible pages into deterministic overlapping chunks.

    Each ``PageRecord`` is chunked independently in the supplied order so no
    chunk ever crosses a page boundary. Pages flagged ``is_low_text=True`` or
    containing only whitespace are skipped without modifying the input records.
    Chunk text is sliced verbatim as ``page.text[char_start:char_end]``.

    Raises:
        ValueError: If ``chunk_size <= 0``, ``chunk_overlap < 0``, or
            ``chunk_overlap >= chunk_size``.
    """
    _validate_parameters(chunk_size, chunk_overlap)

    chunks: list[ChunkRecord] = []
    for page in pages:
        if page.is_low_text or not page.text.strip():
            continue

        spans = _compute_page_spans(page.text, chunk_size, chunk_overlap)
        for chunk_index, (char_start, char_end) in enumerate(spans):
            chunk_id = f"{metadata.doc_id}::p{page.page_number:04d}::c{chunk_index:03d}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=metadata.doc_id,
                    title=metadata.title,
                    document_type=metadata.document_type,
                    circular_number=metadata.circular_number,
                    issue_date=metadata.issue_date,
                    effective_date=metadata.effective_date,
                    effective_date_status=metadata.effective_date_status,
                    status=metadata.status,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    char_start=char_start,
                    char_end=char_end,
                    text=page.text[char_start:char_end],
                )
            )

    return chunks
