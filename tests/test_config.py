from pathlib import Path

import pytest
from pydantic import ValidationError

from regulatory_lens.config import Settings, clear_settings_cache, ensure_directories, get_settings

_ENV_VARS_TO_CLEAR = (
    "PROJECT_ROOT",
    "DATA_DIR",
    "CACHE_DIR",
    "REPORTS_DIR",
    "HF_HOME",
    "TORCH_HOME",
    "LOG_LEVEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "MIN_PAGE_CHARS",
    "EMBEDDING_MODEL",
    "ENABLE_RERANKER",
    "RERANKER_MODEL",
    "RRF_K",
    "TOP_K",
    "CANDIDATE_K",
    "LLM_PROVIDER",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
)


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_cache()
    for var in _ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(var, raising=False)
    yield
    clear_settings_cache()


def test_settings_defaults_and_no_import_side_effects(tmp_path: Path) -> None:
    root = (tmp_path / "proj").resolve()
    settings = Settings(project_root=root, _env_file=None)

    assert settings.project_root == root
    assert settings.data_dir == root / "data"
    assert settings.raw_data_dir == root / "data" / "raw"
    assert settings.processed_data_dir == root / "data" / "processed"
    assert settings.index_dir == root / "data" / "index"
    assert settings.eval_dir == root / "data" / "eval"
    assert settings.reports_dir == root / "reports"
    assert settings.cache_dir == root / ".cache"
    assert settings.hf_home == root / ".cache" / "huggingface"
    assert settings.torch_home == root / ".cache" / "torch"

    # Instantiating Settings must NOT create directories as a side effect.
    assert not root.exists()
    assert not settings.data_dir.exists()
    assert not settings.cache_dir.exists()


def test_ensure_directories_creates_expected_layout(tmp_path: Path) -> None:
    root = (tmp_path / "proj").resolve()
    settings = Settings(project_root=root, _env_file=None)

    created = ensure_directories(settings)

    expected = [
        settings.raw_data_dir,
        settings.processed_data_dir,
        settings.index_dir,
        settings.eval_dir,
        settings.reports_dir,
        settings.tmp_cache_dir,
        settings.pip_cache_dir,
        settings.hf_home,
        settings.torch_home,
    ]
    for path in expected:
        assert path.is_dir(), f"Expected directory to exist: {path}"
        assert path in created


def test_settings_env_var_overrides_and_relative_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_root = (tmp_path / "override_root").resolve()
    monkeypatch.setenv("PROJECT_ROOT", str(custom_root))
    monkeypatch.setenv("DATA_DIR", "custom_data")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("LLM_PROVIDER", "OLLAMA")
    monkeypatch.setenv("TOP_K", "7")

    settings = get_settings()
    assert settings.project_root == custom_root
    assert settings.data_dir == custom_root / "custom_data"
    assert settings.index_dir == custom_root / "custom_data" / "index"
    assert settings.log_level == "DEBUG"
    assert settings.llm_provider == "ollama"
    assert settings.top_k == 7


def test_settings_validation_and_secret_masking(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Settings(project_root=tmp_path, log_level="VERBOSE", _env_file=None)

    with pytest.raises(ValidationError):
        Settings(project_root=tmp_path, llm_provider="unknown_provider", _env_file=None)

    with pytest.raises(ValidationError):
        Settings(project_root=tmp_path, chunk_size=50, _env_file=None)

    with pytest.raises(ValidationError):
        Settings(project_root=tmp_path, chunk_size=500, chunk_overlap=500, _env_file=None)

    with pytest.raises(ValidationError):
        Settings(project_root=tmp_path, top_k=10, candidate_k=5, _env_file=None)

    settings = Settings(
        project_root=tmp_path,
        openai_api_key="sk-super-secret-value-12345",
        _env_file=None,
    )
    rendered = f"{settings!r} {settings!s}"
    assert "sk-super-secret-value-12345" not in rendered
