"""RegulatoryLens: Evidence-first RAG research assistant for official RBI documents."""

from regulatory_lens.config import Settings, clear_settings_cache, ensure_directories, get_settings
from regulatory_lens.exceptions import (
    ConfigurationError,
    IndexIntegrityError,
    IndexNotReadyError,
    ManifestValidationError,
    ProviderUnavailableError,
    RegulatoryLensError,
)
from regulatory_lens.logging_config import configure_logging

__version__ = "0.1.0"

__all__ = [
    "ConfigurationError",
    "IndexIntegrityError",
    "IndexNotReadyError",
    "ManifestValidationError",
    "ProviderUnavailableError",
    "RegulatoryLensError",
    "Settings",
    "__version__",
    "clear_settings_cache",
    "configure_logging",
    "ensure_directories",
    "get_settings",
]
