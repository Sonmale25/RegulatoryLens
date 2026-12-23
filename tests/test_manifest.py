"""Offline unit tests for canonical JSON array corpus manifest loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from regulatory_lens.exceptions import ManifestValidationError
from regulatory_lens.ingestion import load_manifest
from regulatory_lens.models import DocumentMetadata, DocumentStatus

VALID_SHA256 = "a" * 64


def _make_record_dict(doc_id: str = "rbi_doc_001", **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "doc_id": doc_id,
        "regulator": "RBI",
        "title": f"Synthetic Title for {doc_id}",
        "document_type": "notification",
        "status": DocumentStatus.PENDING_VERIFICATION.value,
        "source_url": "https://www.rbi.org.in/example",
        "file_path": f"data/raw/{doc_id}.pdf",
        "sha256": VALID_SHA256,
    }
    data.update(overrides)
    return data


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_load_manifest_single_valid_record(tmp_path: Path) -> None:
    manifest = _write_json(tmp_path / "corpus_manifest.json", [_make_record_dict()])
    records = load_manifest(manifest)

    assert len(records) == 1
    assert isinstance(records[0], DocumentMetadata)
    assert records[0].doc_id == "rbi_doc_001"
    assert records[0].sha256 == VALID_SHA256


def test_load_manifest_multiple_valid_records(tmp_path: Path) -> None:
    manifest = _write_json(
        tmp_path / "corpus_manifest.json",
        [_make_record_dict("rbi_doc_001"), _make_record_dict("rbi_doc_002")],
    )
    records = load_manifest(manifest)
    assert [r.doc_id for r in records] == ["rbi_doc_001", "rbi_doc_002"]


def test_load_manifest_empty_array(tmp_path: Path) -> None:
    manifest = _write_json(tmp_path / "empty.json", [])
    assert load_manifest(manifest) == []


def test_load_manifest_malformed_json(tmp_path: Path) -> None:
    manifest = tmp_path / "bad.json"
    manifest.write_text("[{invalid json", encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="malformed JSON"):
        load_manifest(manifest)


def test_load_manifest_non_array_top_level_value(tmp_path: Path) -> None:
    manifest = _write_json(tmp_path / "object.json", _make_record_dict())
    with pytest.raises(ManifestValidationError, match="expected a top-level JSON array"):
        load_manifest(manifest)


def test_load_manifest_non_object_array_element(tmp_path: Path) -> None:
    manifest = _write_json(
        tmp_path / "bad_elem.json",
        [_make_record_dict("rbi_doc_001"), "not-an-object"],
    )
    with pytest.raises(ManifestValidationError, match="record 2.*expected a JSON object"):
        load_manifest(manifest)


def test_load_manifest_invalid_metadata_reports_record_position(tmp_path: Path) -> None:
    manifest = _write_json(
        tmp_path / "invalid_meta.json",
        [
            _make_record_dict("rbi_doc_001"),
            _make_record_dict("rbi_doc_002", regulator="SEBI"),
        ],
    )
    with pytest.raises(ManifestValidationError, match="record 2.*invalid DocumentMetadata"):
        load_manifest(manifest)


def test_load_manifest_duplicate_doc_id_reports_both_positions(tmp_path: Path) -> None:
    manifest = _write_json(
        tmp_path / "dup.json",
        [
            _make_record_dict("rbi_doc_001"),
            _make_record_dict("rbi_doc_002"),
            _make_record_dict("rbi_doc_001"),
        ],
    )
    with pytest.raises(
        ManifestValidationError,
        match="record 3.*duplicate doc_id.*record 1",
    ):
        load_manifest(manifest)


def test_load_manifest_invalid_sha256(tmp_path: Path) -> None:
    manifest = _write_json(
        tmp_path / "bad_hash.json",
        [_make_record_dict("rbi_doc_001", sha256="12345")],
    )
    with pytest.raises(ManifestValidationError, match=r"(?s)record 1.*sha256"):
        load_manifest(manifest)


def test_load_manifest_whitespace_only_file(tmp_path: Path) -> None:
    manifest = tmp_path / "ws.json"
    manifest.write_text("  \n\t\r\n  ", encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="empty or whitespace-only"):
        load_manifest(manifest)


def test_load_manifest_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError, match="Manifest file not found"):
        load_manifest(missing)


def test_load_manifest_invalid_utf8(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ManifestValidationError, match="UTF-8"):
        load_manifest(bad_utf8)


def test_load_manifest_directory_path(tmp_path: Path) -> None:
    with pytest.raises(ManifestValidationError, match="not a file"):
        load_manifest(tmp_path)
