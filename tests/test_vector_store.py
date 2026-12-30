"""Offline test-first unit tests for FAISS ``IndexFlatIP`` ``VectorStore``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from regulatory_lens.exceptions import IndexIntegrityError, IndexNotReadyError
from regulatory_lens.indexing.vector_store import VectorStore

# Sidecar mapping convention (no pickle): saving ``<path>`` writes ordered
# string chunk IDs to ``<path>.ids.json`` as a UTF-8 JSON array.


def _unit_vectors(rows: list[list[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / norms).astype(np.float32)


def test_vector_store_init_validation() -> None:
    store = VectorStore(embedding_dim=4)
    assert store.embedding_dim == 4
    assert store.ntotal == 0

    with pytest.raises(ValueError):
        VectorStore(embedding_dim=0)

    with pytest.raises(ValueError):
        VectorStore(embedding_dim=-8)


def test_vector_store_build_and_search_cosine_ordering() -> None:
    store = VectorStore(embedding_dim=3)
    ids = ["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001", "rbi_doc_001::p0001::c002"]
    vectors = _unit_vectors(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    vectors_copy = vectors.copy()
    ids_copy = list(ids)

    store.build(ids, vectors)

    assert store.ntotal == 3
    assert ids == ids_copy
    np.testing.assert_array_equal(vectors, vectors_copy)

    query = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    hits = store.search(query, top_k=3)

    assert [cid for cid, _ in hits] == ids
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[1][1] == pytest.approx(0.8, abs=1e-5)
    assert hits[2][1] == pytest.approx(0.0, abs=1e-5)


def test_vector_store_build_empty_and_search_empty() -> None:
    store = VectorStore(embedding_dim=3)
    query = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)

    assert store.search(query, top_k=5) == []

    store.build([], np.empty((0, 3), dtype=np.float32))
    assert store.ntotal == 0
    assert store.search(query, top_k=5) == []


def test_vector_store_build_validation_errors() -> None:
    store = VectorStore(embedding_dim=3)
    valid_vec = _unit_vectors([[1.0, 0.0, 0.0]])

    # ID/vector count mismatch
    with pytest.raises(IndexIntegrityError, match="length"):
        store.build(["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001"], valid_vec)

    # Duplicate chunk IDs
    two_vecs = _unit_vectors([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(IndexIntegrityError, match="duplicate"):
        store.build(["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c000"], two_vecs)

    # Wrong dimension
    wrong_dim = _unit_vectors([[1.0, 0.0]])
    with pytest.raises(ValueError, match="dimension"):
        store.build(["rbi_doc_001::p0001::c000"], wrong_dim)

    # Non-2-D array
    with pytest.raises(ValueError, match="2-D"):
        store.build(["rbi_doc_001::p0001::c000"], np.asarray([1.0, 0.0, 0.0], dtype=np.float32))

    # Unsupported dtype
    with pytest.raises(ValueError, match="float32"):
        store.build(["rbi_doc_001::p0001::c000"], np.asarray([[1.0, 0.0, 0.0]], dtype=np.float64))

    # NaN / Inf
    with pytest.raises(ValueError, match="finite"):
        store.build(
            ["rbi_doc_001::p0001::c000"], np.asarray([[np.nan, 0.0, 0.0]], dtype=np.float32)
        )

    with pytest.raises(ValueError, match="finite"):
        store.build(
            ["rbi_doc_001::p0001::c000"], np.asarray([[np.inf, 0.0, 0.0]], dtype=np.float32)
        )

    # Unnormalized vector
    with pytest.raises(ValueError, match="normalized"):
        store.build(["rbi_doc_001::p0001::c000"], np.asarray([[2.0, 0.0, 0.0]], dtype=np.float32))


def test_vector_store_deterministic_tie_breaking() -> None:
    store = VectorStore(embedding_dim=2)
    ids = ["rbi_doc_001::p0001::c002", "rbi_doc_001::p0001::c000"]
    vectors = _unit_vectors([[1.0, 0.0], [1.0, 0.0]])
    store.build(ids, vectors)

    query = np.asarray([1.0, 0.0], dtype=np.float32)
    first = store.search(query, top_k=2)
    second = store.search(query, top_k=2)

    assert first == second
    assert [cid for cid, _ in first] == [
        "rbi_doc_001::p0001::c000",
        "rbi_doc_001::p0001::c002",
    ]


def test_vector_store_search_validation_and_top_k() -> None:
    store = VectorStore(embedding_dim=3)
    store.build(
        ["rbi_doc_001::p0001::c000"],
        _unit_vectors([[1.0, 0.0, 0.0]]),
    )
    query = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)

    assert store.search(query, top_k=0) == []
    with pytest.raises(ValueError):
        store.search(query, top_k=-1)

    with pytest.raises(ValueError, match="dimension"):
        store.search(np.asarray([1.0, 0.0], dtype=np.float32), top_k=1)

    with pytest.raises(ValueError, match="1-D"):
        store.search(np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32), top_k=1)

    with pytest.raises(ValueError, match="float32"):
        store.search(np.asarray([1.0, 0.0, 0.0], dtype=np.float64), top_k=1)

    with pytest.raises(ValueError, match="finite"):
        store.search(np.asarray([np.nan, 0.0, 0.0], dtype=np.float32), top_k=1)

    with pytest.raises(ValueError, match="normalized"):
        store.search(np.asarray([3.0, 0.0, 0.0], dtype=np.float32), top_k=1)


def test_vector_store_save_load_roundtrip_and_empty_index(tmp_path: Path) -> None:
    store = VectorStore(embedding_dim=3)
    ids = ["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001"]
    vectors = _unit_vectors([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    store.build(ids, vectors)

    index_path = tmp_path / "faiss.index"
    store.save(index_path)

    ids_sidecar = Path(f"{index_path}.ids.json")
    assert index_path.exists()
    assert ids_sidecar.exists()
    assert json.loads(ids_sidecar.read_text(encoding="utf-8")) == ids

    loaded = VectorStore.load(index_path)
    query = np.asarray([0.6, 0.8, 0.0], dtype=np.float32)
    assert loaded.embedding_dim == 3
    assert loaded.ntotal == 2
    assert loaded.search(query, top_k=2) == store.search(query, top_k=2)

    # Empty index round-trip
    empty_store = VectorStore(embedding_dim=4)
    empty_path = tmp_path / "empty.index"
    empty_store.save(empty_path)
    loaded_empty = VectorStore.load(empty_path)
    assert loaded_empty.embedding_dim == 4
    assert loaded_empty.ntotal == 0


def test_vector_store_load_missing_corrupt_and_mismatched_sidecar(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.index"
    with pytest.raises(IndexNotReadyError):
        VectorStore.load(missing_path)

    corrupt_path = tmp_path / "corrupt.index"
    corrupt_path.write_bytes(b"not a valid faiss index")
    Path(f"{corrupt_path}.ids.json").write_text("[]", encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        VectorStore.load(corrupt_path)

    # Valid FAISS index with mismatched sidecar ID count
    store = VectorStore(embedding_dim=3)
    store.build(["rbi_doc_001::p0001::c000"], _unit_vectors([[1.0, 0.0, 0.0]]))
    mismatch_path = tmp_path / "mismatch.index"
    store.save(mismatch_path)
    Path(f"{mismatch_path}.ids.json").write_text(
        json.dumps(["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001"]),
        encoding="utf-8",
    )
    with pytest.raises(IndexIntegrityError, match="mismatch"):
        VectorStore.load(mismatch_path)
