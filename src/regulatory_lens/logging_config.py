"""Centralized logging configuration with sensitive-token redaction."""

import logging
import re
from typing import TextIO

from regulatory_lens.exceptions import ConfigurationError

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{8,}\b"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([^\s,;]+)"),
)


def _redact_text(text: str) -> str:
    redacted = text
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx == 3:
            redacted = pattern.sub(r"\1[REDACTED]", redacted)
        elif idx == 2:
            redacted = pattern.sub("Bearer [REDACTED]", redacted)
        else:
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Best-effort redaction of API keys or bearer tokens from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _redact_text(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        if record.exc_text:
            record.exc_text = _redact_text(record.exc_text)
        return True


def configure_logging(
    level: str = "INFO",
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure and return the root 'regulatory_lens' logger idempotently."""
    normalized = level.strip().upper()
    if normalized not in _VALID_LEVELS:
        raise ConfigurationError(f"Unsupported log level: {level!r}")

    logger = logging.getLogger("regulatory_lens")
    logger.setLevel(getattr(logging, normalized))
    logger.propagate = False

    # Replace existing handlers so repeated calls stay idempotent without duplicates.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    for existing_filter in list(logger.filters):
        logger.removeFilter(existing_filter)
    redacting_filter = SecretRedactingFilter()
    logger.addFilter(redacting_filter)

    handler = logging.StreamHandler(stream)
    handler.setLevel(getattr(logging, normalized))
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(redacting_filter)
    logger.addHandler(handler)
    return logger
