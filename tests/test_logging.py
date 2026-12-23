import io
import logging

import pytest

from regulatory_lens.exceptions import ConfigurationError
from regulatory_lens.logging_config import configure_logging


def test_configure_logging_level_and_format() -> None:
    stream = io.StringIO()
    logger = configure_logging(level="DEBUG", stream=stream)

    assert logger.name == "regulatory_lens"
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 1

    logger.debug("debug message")
    output = stream.getvalue()
    assert "DEBUG" in output
    assert "regulatory_lens" in output
    assert "debug message" in output


def test_configure_logging_is_idempotent() -> None:
    stream_one = io.StringIO()
    stream_two = io.StringIO()

    configure_logging(level="INFO", stream=stream_one)
    logger = configure_logging(level="WARNING", stream=stream_two)

    assert len(logger.handlers) == 1
    logger.info("should be filtered out")
    logger.warning("visible warning")

    assert stream_one.getvalue() == ""
    assert "visible warning" in stream_two.getvalue()
    assert "should be filtered out" not in stream_two.getvalue()


def test_configure_logging_rejects_invalid_level() -> None:
    with pytest.raises(ConfigurationError):
        configure_logging(level="TRACE")


def test_logging_redacts_sensitive_tokens() -> None:
    stream = io.StringIO()
    logger = configure_logging(level="INFO", stream=stream)

    logger.info(
        "Keys sk-abcdef1234567890abcdef, AIzaSyDummyKeyValue1234567890, "
        "api_key=supersecret999, Bearer mytokenvalue123"
    )
    output = stream.getvalue()

    assert "sk-abcdef1234567890abcdef" not in output
    assert "AIzaSyDummyKeyValue1234567890" not in output
    assert "supersecret999" not in output
    assert "mytokenvalue123" not in output
    assert "[REDACTED]" in output
