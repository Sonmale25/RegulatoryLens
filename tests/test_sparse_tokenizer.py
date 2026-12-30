"""Offline test-first unit tests for the regulatory-friendly sparse tokenizer."""

from __future__ import annotations

import pytest
from regulatory_lens.indexing.sparse_index import tokenize_regulatory_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("RBI/2023-24/53", ["rbi/2023-24/53"]),
        ("45-IA", ["45-ia"]),
        ("sec-12a", ["sec-12a"]),
        ("4.5", ["4.5"]),
        ("1.2.3", ["1.2.3"]),
        ("2025-05-08", ["2025-05-08"]),
        ("KYC NBFC PPI", ["kyc", "nbfc", "ppi"]),
        ("KYC.", ["kyc"]),
        ("(NBFC),", ["nbfc"]),
        ("4.5.", ["4.5"]),
        ("", []),
        ("   \t\n  ", []),
        ("... --- /// ( ) , ; ! ?", []),
    ],
)
def test_tokenize_regulatory_text_patterns(text: str, expected: list[str]) -> None:
    assert tokenize_regulatory_text(text) == expected


def test_tokenize_regulatory_text_mixed_sentence() -> None:
    text = (
        "Under Circular RBI/2023-24/53 (dated 2025-05-08), Section 45-IA applies "
        "to NBFC entities at rate 4.5% for KYC compliance."
    )
    tokens = tokenize_regulatory_text(text)
    assert tokens == [
        "under",
        "circular",
        "rbi/2023-24/53",
        "dated",
        "2025-05-08",
        "section",
        "45-ia",
        "applies",
        "to",
        "nbfc",
        "entities",
        "at",
        "rate",
        "4.5",
        "for",
        "kyc",
        "compliance",
    ]


def test_tokenize_regulatory_text_is_deterministic() -> None:
    sample = "RBI/2023-24/53 Sec-12a (KYC), effective 2025-05-08."
    first = tokenize_regulatory_text(sample)
    second = tokenize_regulatory_text(sample)
    assert first == second
