"""Unit tests for normalization helper functions."""

from __future__ import annotations

from src.normalisation.helper import (
    normalize_date,
    normalize_int,
    normalize_money_to_int,
    normalize_text,
)


def test_normalize_money_to_int_accepts_float() -> None:
    """Money normalization should handle numeric float input from LLM outputs."""
    assert normalize_money_to_int(3.65) == 365


def test_normalize_money_to_int_accepts_int() -> None:
    """Money normalization should handle numeric integer input."""
    assert normalize_money_to_int(49) == 49


def test_normalize_int_accepts_numeric_types() -> None:
    """Integer normalization should support both int and float payloads."""
    assert normalize_int(7) == 7
    assert normalize_int(7.0) == 7


def test_normalize_text_and_date_accept_non_string_inputs() -> None:
    """Text/date normalization should not crash when non-string values are provided."""
    assert normalize_text(123) == "123"
    assert normalize_date(20250101) is None

