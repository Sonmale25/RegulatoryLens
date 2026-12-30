"""Offline test-first unit tests for lazy-loaded ``Embedder`` wrapper."""

from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from regulatory_lens.exceptions import ConfigurationError
from regulatory_lens.indexing.embedder import Embedder
from regulatory_lens.indexing.vector_store import VectorStore


class _FakeSentenceModel:
    """Minimal fake matching the subset of SentenceTransformer used by Embedder."""

    def __init__(
        self,
        vectors_by_text: dict[str, list[float]] | None = None,
        *,
        dim: int = 3,
        raw_output: np.ndarray | None = None,
    ) -> None:
        self._dim = dim
        self._vectors_by_text = vectors_by_text or {}
        self._raw_output = raw_output
        self.calls: list[dict[str, object]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        self.calls.append(
            {
                "texts": list(texts),
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        if self._raw_output is not None:
            return self._raw_output
        rows = [self._vectors_by_text.get(text, [1.0] + [0.0] * (self._dim - 1)) for text in texts]
        arr = np.asarray(rows, dtype=np.float32)
        if normalize_embeddings and arr.size > 0:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            safe_norms = np.where(norms == 0.0, 1.0, norms)
            arr = (arr / safe_norms).astype(np.float32)
        return arr


def test_embedder_construction_is_lazy_and_forwards_loader_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, object]] = []

    class _RecordingST:
        def __init__(
            self,
            model_name: str,
            *,
            device: str = "cpu",
            cache_folder: str | None = None,
        ) -> None:
            created.append(
                {
                    "model_name": model_name,
                    "device": device,
                    "cache_folder": cache_folder,
                }
            )
            self._inner = _FakeSentenceModel(dim=3)

        def get_sentence_embedding_dimension(self) -> int:
            return self._inner.get_sentence_embedding_dimension()

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            return self._inner.encode(texts, **kwargs)

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _RecordingST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    cache_dir = tmp_path / "hf_cache"
    embedder = Embedder(
        model_name="BAAI/bge-small-en-v1.5",
        device="cpu",
        batch_size=16,
        cache_folder=cache_dir,
    )
    # Must not instantiate or load the model during __init__.
    assert created == []

    vectors = embedder.encode_texts(["hello regulatory world"])
    assert len(created) == 1
    assert created[0] == {
        "model_name": "BAAI/bge-small-en-v1.5",
        "device": "cpu",
        "cache_folder": str(cache_dir),
    }
    assert vectors.shape == (1, 3)


def test_embedder_invalid_init_and_dimension_hint_behavior() -> None:
    with pytest.raises(ValueError):
        Embedder(model_name="")
    with pytest.raises(ValueError):
        Embedder(batch_size=0)
    with pytest.raises(ValueError):
        Embedder(embedding_dim=0)
    with pytest.raises(ValueError):
        Embedder(embedding_dim=-3)

    # Dimension hint allows empty encode_texts([]) without loading the model.
    embedder_hint = Embedder(embedding_dim=4)
    empty = embedder_hint.encode_texts([])
    assert empty.shape == (0, 4)
    assert empty.dtype == np.float32

    # Mismatched dimension hint raises ConfigurationError when model loads.
    mismatch = Embedder(embedding_dim=4, _model=_FakeSentenceModel(dim=3))
    with pytest.raises(ConfigurationError, match="dimension mismatch"):
        _ = mismatch.embedding_dim


def test_embedder_encode_texts_normalizes_preserves_order_and_forwards_batch() -> None:
    fake = _FakeSentenceModel(
        {
            "first": [3.0, 4.0, 0.0],
            "second": [0.0, 0.0, 5.0],
        },
        dim=3,
    )
    embedder = Embedder(batch_size=8, _model=fake)

    vectors = embedder.encode_texts(["first", "second"])

    assert embedder.embedding_dim == 3
    assert vectors.dtype == np.float32
    assert vectors.shape == (2, 3)
    assert vectors.flags["C_CONTIGUOUS"] is True
    assert fake.calls[0]["batch_size"] == 8
    assert fake.calls[0]["normalize_embeddings"] is True
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(vectors[0], [0.6, 0.8, 0.0], atol=1e-5)
    np.testing.assert_allclose(vectors[1], [0.0, 0.0, 1.0], atol=1e-5)

    # Compatible with VectorStore's strict normalized float32 contract.
    store = VectorStore(embedding_dim=3)
    store.build(["rbi_doc_001::p0001::c000", "rbi_doc_001::p0001::c001"], vectors)
    assert store.ntotal == 2


def test_embedder_encode_query_and_blank_query_rejection() -> None:
    fake = _FakeSentenceModel({"what is kyc?": [0.0, 3.0, 4.0]}, dim=3)
    embedder = Embedder(_model=fake)

    q_vec = embedder.encode_query("what is kyc?")
    assert q_vec.shape == (3,)
    assert q_vec.dtype == np.float32
    assert q_vec.flags["C_CONTIGUOUS"] is True
    np.testing.assert_allclose(q_vec, [0.0, 0.6, 0.8], atol=1e-5)

    # Compatible with VectorStore.search().
    store = VectorStore(embedding_dim=3)
    store.build(["rbi_doc_001::p0001::c000"], q_vec.reshape(1, -1))
    hits = store.search(q_vec, top_k=1)
    assert hits[0][0] == "rbi_doc_001::p0001::c000"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError, match="empty"):
        embedder.encode_query("")
    with pytest.raises(ValueError, match="empty"):
        embedder.encode_query("   \t\n  ")


@pytest.mark.parametrize(
    ("bad_output", "expected_match"),
    [
        (np.asarray([1.0, 0.0, 0.0], dtype=np.float32), "2-D"),
        (np.asarray([[1.0, 0.0]], dtype=np.float32), "dimension"),
        (np.asarray([[np.nan, 0.0, 0.0]], dtype=np.float32), "finite"),
        (np.asarray([[np.inf, 0.0, 0.0]], dtype=np.float32), "finite"),
        (np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32), "zero-norm"),
    ],
)
def test_embedder_rejects_invalid_model_outputs(
    bad_output: np.ndarray,
    expected_match: str,
) -> None:
    fake = _FakeSentenceModel(dim=3, raw_output=bad_output)
    embedder = Embedder(_model=fake)

    with pytest.raises(ValueError, match=expected_match):
        embedder.encode_texts(["test"])


def test_embedder_wraps_loader_and_missing_dependency_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing optional dependency
    real_import = builtins.__import__

    def fake_missing_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "sentence_transformers":
            raise ImportError("No module named 'sentence_transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_missing_import)

    missing_embedder = Embedder(model_name="BAAI/bge-small-en-v1.5")
    with pytest.raises(ConfigurationError, match="sentence-transformers") as missing_exc:
        missing_embedder.encode_texts(["hello"])
    assert isinstance(missing_exc.value.__cause__, ImportError)

    # Model load runtime failure
    monkeypatch.setattr(builtins, "__import__", real_import)

    class _FailingST:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("offline cache miss")

    failing_module = types.ModuleType("sentence_transformers")
    failing_module.SentenceTransformer = _FailingST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", failing_module)

    failing_embedder = Embedder(model_name="BAAI/bge-small-en-v1.5")
    with pytest.raises(ConfigurationError, match="BAAI/bge-small-en-v1.5") as load_exc:
        failing_embedder.encode_texts(["hello"])
    assert isinstance(load_exc.value.__cause__, RuntimeError)
