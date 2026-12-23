"""Centralized Pydantic Settings configuration and path management."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_VALID_LLM_PROVIDERS = {"mock", "ollama", "openai_compatible", "gemini"}


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from defaults, .env, and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Core paths (side-effect free on instantiation)
    project_root: Path = Field(default_factory=_default_project_root)
    data_dir_override: Path | None = Field(default=None, alias="DATA_DIR")
    cache_dir_override: Path | None = Field(default=None, alias="CACHE_DIR")
    reports_dir_override: Path | None = Field(default=None, alias="REPORTS_DIR")
    hf_home_override: Path | None = Field(default=None, alias="HF_HOME")
    torch_home_override: Path | None = Field(default=None, alias="TORCH_HOME")

    # Logging
    log_level: str = Field(default="INFO")

    # Ingestion & chunking defaults
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=180, ge=0)
    min_page_chars: int = Field(default=30, ge=0)

    # Retrieval defaults
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    enable_reranker: bool = Field(default=False)
    reranker_model: str = Field(default="BAAI/bge-reranker-base")
    rrf_k: int = Field(default=60, ge=1)
    top_k: int = Field(default=5, ge=1)
    candidate_k: int = Field(default=20, ge=1)

    # Generation / LLM provider defaults
    llm_provider: str = Field(default="mock")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="qwen-fast:latest")
    openai_api_key: SecretStr | None = Field(default=None)
    gemini_api_key: SecretStr | None = Field(default=None)

    @field_validator("project_root", mode="before")
    @classmethod
    def _coerce_project_root(cls, value: object) -> Path:
        return Path(str(value)).expanduser().resolve()

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in _VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(_VALID_LOG_LEVELS))
            raise ValueError(f"Invalid log_level '{value}'. Expected one of: {allowed}")
        return normalized

    @field_validator("llm_provider")
    @classmethod
    def _validate_llm_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in _VALID_LLM_PROVIDERS:
            allowed = ", ".join(sorted(_VALID_LLM_PROVIDERS))
            raise ValueError(f"Invalid llm_provider '{value}'. Expected one of: {allowed}")
        return normalized

    @model_validator(mode="after")
    def _validate_paths_and_relations(self) -> "Settings":
        for field_name in (
            "data_dir_override",
            "cache_dir_override",
            "reports_dir_override",
            "hf_home_override",
            "torch_home_override",
        ):
            raw_path = getattr(self, field_name)
            if raw_path is not None:
                expanded = raw_path.expanduser()
                if not expanded.is_absolute():
                    expanded = self.project_root / expanded
                setattr(self, field_name, expanded)

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        return self

    @property
    def data_dir(self) -> Path:
        return self.data_dir_override or (self.project_root / "data")

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def reports_dir(self) -> Path:
        return self.reports_dir_override or (self.project_root / "reports")

    @property
    def cache_dir(self) -> Path:
        return self.cache_dir_override or (self.project_root / ".cache")

    @property
    def tmp_cache_dir(self) -> Path:
        return self.cache_dir / "tmp"

    @property
    def pip_cache_dir(self) -> Path:
        return self.cache_dir / "pip"

    @property
    def hf_home(self) -> Path:
        return self.hf_home_override or (self.cache_dir / "huggingface")

    @property
    def torch_home(self) -> Path:
        return self.torch_home_override or (self.cache_dir / "torch")


def ensure_directories(settings: Settings) -> list[Path]:
    """Explicitly create required project data, reports, and cache directories."""
    targets = [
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
    for directory in targets:
        directory.mkdir(parents=True, exist_ok=True)
    return targets


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached Settings instance (useful for tests)."""
    get_settings.cache_clear()
