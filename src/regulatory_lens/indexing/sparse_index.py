"""Regulatory-friendly sparse tokenization and JSONL BM25 corpus persistence."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path

from rank_bm25 import BM25Okapi

from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError
from regulatory_lens.models import ChunkRecord

_REGULATORY_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


def tokenize_regulatory_text(text: str) -> list[str]:
    """Lowercase and tokenize text while preserving regulatory identifiers.

    Retains alphanumeric tokens containing internal ``/``, ``-``, or ``.``
    separators (e.g., ``rbi/2023-24/53``, ``45-ia``, ``4.5``, ``2025-05-08``)
    while stripping surrounding punctuation. Returns ``[]`` for empty,
    whitespace-only, or punctuation-only input.
    """
    return _REGULATORY_TOKEN_RE.findall(text.lower())


def save_bm25_corpus(path: Path, chunks: Sequence[ChunkRecord]) -> None:
    """Persist tokenized chunks as plain UTF-8 JSONL using an atomic write.

    Each line contains ``{"chunk_id": "...", "tokens": [...]}`` aligned 1:1 with
    the supplied chunk ordering. Chunks with no extractable tokens are retained
    with ``"tokens": []``. No ``pickle`` serialization is used.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
            newline="\n",
        ) as handle:
            tmp_path = Path(handle.name)
            for chunk in chunks:
                record = {
                    "chunk_id": chunk.chunk_id,
                    "tokens": tokenize_regulatory_text(chunk.text),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def load_bm25_corpus(path: Path) -> tuple[list[str], list[list[str]]]:
    """Load and validate a UTF-8 JSONL BM25 corpus into ``(chunk_ids, tokens)``.

    An empty file returns ``([], [])``. No ``pickle`` deserialization is used.

    Raises:
        IndexNotReadyError: If ``path`` does not exist.
        IndexIntegrityError: If the file is not a regular file, is invalid UTF-8,
            contains malformed JSON or invalid record structure, has empty/invalid
            ``chunk_id`` values, contains non-string tokens, or has duplicate
            ``chunk_id`` entries.
    """
    target = Path(path)
    if not target.exists():
        raise IndexNotReadyError(f"BM25 corpus file not found: {target}")
    if not target.is_file():
        raise IndexIntegrityError(f"BM25 corpus path is not a file: {target}")

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise IndexIntegrityError(f"BM25 corpus {target} is not valid UTF-8") from exc

    chunk_ids: list[str] = []
    tokenized_corpus: list[list[str]] = []
    seen_ids: dict[str, int] = {}

    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise IndexIntegrityError(
                f"BM25 corpus {target} line {line_no}: malformed JSON ({exc.msg})"
            ) from exc

        if not isinstance(payload, dict):
            raise IndexIntegrityError(
                f"BM25 corpus {target} line {line_no}: expected a JSON object, "
                f"got {type(payload).__name__}"
            )

        if "chunk_id" not in payload or "tokens" not in payload:
            raise IndexIntegrityError(
                f"BM25 corpus {target} line {line_no}: missing required 'chunk_id' or 'tokens'"
            )

        chunk_id = payload["chunk_id"]
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise IndexIntegrityError(
                f"BM25 corpus {target} line {line_no}: 'chunk_id' must be a non-empty string"
            )

        tokens = payload["tokens"]
        if not isinstance(tokens, list) or not all(isinstance(tok, str) for tok in tokens):
            raise IndexIntegrityError(
                f"BM25 corpus {target} line {line_no}: 'tokens' must be a list of strings"
            )

        if chunk_id in seen_ids:
            first_line = seen_ids[chunk_id]
            raise IndexIntegrityError(
                f"BM25 corpus {target} line {line_no}: duplicate chunk_id {chunk_id!r} "
                f"(first defined on line {first_line})"
            )

        seen_ids[chunk_id] = line_no
        chunk_ids.append(chunk_id)
        tokenized_corpus.append(tokens)

    return chunk_ids, tokenized_corpus


class SparseIndex:
    """In-memory BM25Okapi index aligned 1:1 with ordered ``chunk_ids``."""

    def __init__(
        self,
        chunk_ids: Sequence[str],
        tokenized_corpus: Sequence[Sequence[str]],
    ) -> None:
        if len(chunk_ids) != len(tokenized_corpus):
            raise IndexIntegrityError(
                f"BM25 corpus length mismatch: {len(chunk_ids)} chunk_ids vs "
                f"{len(tokenized_corpus)} tokenized entries"
            )

        seen: set[str] = set()
        for idx, cid in enumerate(chunk_ids, start=1):
            if cid in seen:
                raise IndexIntegrityError(
                    f"BM25 corpus contains duplicate chunk_id {cid!r} at position {idx}"
                )
            seen.add(cid)

        self._chunk_ids: list[str] = list(chunk_ids)
        corpus_copy: list[list[str]] = [list(tokens) for tokens in tokenized_corpus]
        has_tokens = any(corpus_copy)
        self._bm25: BM25Okapi | None = BM25Okapi(corpus_copy) if has_tokens else None

    @classmethod
    def from_path(cls, path: Path) -> SparseIndex:
        """Load a persisted JSONL BM25 corpus and construct a ``SparseIndex``."""
        chunk_ids, tokenized_corpus = load_bm25_corpus(path)
        return cls(chunk_ids, tokenized_corpus)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Return up to ``top_k`` ``(chunk_id, raw_bm25_score)`` hits with score > 0.

        Results are sorted by descending raw BM25 score, then ascending ``chunk_id``.
        """
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if top_k == 0 or self._bm25 is None:
            return []

        query_tokens = tokenize_regulatory_text(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        matches = [
            (cid, float(score))
            for cid, score in zip(self._chunk_ids, scores, strict=True)
            if float(score) > 0.0
        ]
        matches.sort(key=lambda item: (-item[1], item[0]))
        return matches[:top_k]
