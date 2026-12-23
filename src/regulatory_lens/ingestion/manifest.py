"""Manifest loader and validator for the canonical RBI JSON corpus manifest."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from regulatory_lens.exceptions import ManifestValidationError
from regulatory_lens.models import DocumentMetadata


def load_manifest(manifest_path: str | Path) -> list[DocumentMetadata]:
    """Load and validate a UTF-8 JSON array manifest of ``DocumentMetadata`` objects.

    An empty JSON array (``[]``) is valid and returns an empty list. Whitespace-only
    files are rejected as malformed JSON.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ManifestValidationError: If the path is not a file, cannot be decoded as UTF-8,
            contains malformed JSON, is not a top-level JSON array, contains non-object
            entries, fails ``DocumentMetadata`` validation, or contains duplicate
            ``doc_id`` values.
    """
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    if not path.is_file():
        raise ManifestValidationError(f"Manifest path is not a file: {path}")

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ManifestValidationError(f"Manifest file is not valid UTF-8: {path}") from exc

    if not content.strip():
        raise ManifestValidationError(f"Manifest {path}: file is empty or whitespace-only")

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ManifestValidationError(
            f"Manifest {path}: malformed JSON at line {exc.lineno}, column {exc.colno} ({exc.msg})"
        ) from exc

    if not isinstance(payload, list):
        raise ManifestValidationError(
            f"Manifest {path}: expected a top-level JSON array, got {type(payload).__name__}"
        )

    records: list[DocumentMetadata] = []
    seen_doc_ids: dict[str, int] = {}

    for position, entry in enumerate(payload, start=1):
        if not isinstance(entry, dict):
            raise ManifestValidationError(
                f"Manifest {path} record {position}: expected a JSON object, "
                f"got {type(entry).__name__}"
            )

        try:
            record = DocumentMetadata.model_validate(entry)
        except ValidationError as exc:
            raise ManifestValidationError(
                f"Manifest {path} record {position}: invalid DocumentMetadata: {exc}"
            ) from exc

        if record.doc_id in seen_doc_ids:
            first_position = seen_doc_ids[record.doc_id]
            raise ManifestValidationError(
                f"Manifest {path} record {position}: duplicate doc_id {record.doc_id!r} "
                f"(first defined at record {first_position})"
            )

        seen_doc_ids[record.doc_id] = position
        records.append(record)

    return records
