"""Domain exception hierarchy for RegulatoryLens."""


class RegulatoryLensError(Exception):
    """Base exception for all RegulatoryLens errors."""


class ConfigurationError(RegulatoryLensError):
    """Raised when configuration or logging setup is invalid."""


class ManifestValidationError(RegulatoryLensError):
    """Raised when corpus manifest metadata or PDF checksum validation fails."""


class DocumentExtractionError(RegulatoryLensError):
    """Raised when PDF text extraction fails due to corrupt, unreadable, or encrypted files."""


class IndexNotReadyError(RegulatoryLensError):
    """Raised when required local index artifacts are missing."""


class IndexIntegrityError(RegulatoryLensError):
    """Raised when persisted index artifacts fail consistency checks."""


class ProviderUnavailableError(RegulatoryLensError):
    """Raised when a configured LLM provider is unreachable or misconfigured."""
