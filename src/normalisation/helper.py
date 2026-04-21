"""Normalization helpers for cleaned API output fields."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any


def normalize_text(value: Any) -> str | None:
    """
    Normalize free-form text by collapsing whitespace and trimming edges.

    Args:
        value (Any): Raw text value.

    Returns:
        str | None: Normalized text, or `None` if input is empty/`None`.
    """
    if value is None:
        return None

    value = str(value)
    value = re.sub(r"\s+", " ", value).strip()
    return value or None


def normalize_provider_name(value: Any) -> str | None:
    """
    Normalize provider name text and strip known organization prefix text.

    Args:
        value (Any): Raw provider name text.

    Returns:
        str | None: Normalized provider name, or `None` if no usable text remains.
    """
    value = normalize_text(value)
    if value is None:
        return None

    value = value.replace("Fullerton Health", "").strip()
    value = re.sub(r"\s+", " ", value).strip()
    return value or None


def normalize_int(value: Any) -> int | None:
    """
    Extract the first integer-like token from text and return it as `int`.

    Args:
        value (Any): Raw text containing a numeric token.

    Returns:
        int | None: Parsed integer value, or `None` if no digits are found.
    """
    if value is None:
        return None

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        return int(value)

    value = str(value)
    match = re.search(r"\d+", value)
    if not match:
        return None

    return int(match.group(0))


def normalize_money_to_int(value: Any) -> int | None:
    """
    Normalize money-like text into an integer by stripping non-digit characters.

    Args:
        value (Any): Raw money text (for example `$3,000.00` or `12.50`).

    Returns:
        int | None: Digits-only integer form, or `None` if no digits are found.
    """
    if value is None:
        return None

    value = str(value)
    digits = re.sub(r"[^0-9]", "", value)
    if not digits:
        return None

    return int(digits)


def normalize_date(value: Any) -> str | None:
    """
    Parse a supported date format and normalize it to `DD/MM/YYYY`.

    Args:
        value (Any): Raw date text.

    Returns:
        str | None: Normalized date string in `DD/MM/YYYY`, or `None` if parsing fails.
    """
    if value is None:
        return None

    value = str(value)
    value = normalize_text(value)
    if value is None:
        return None

    candidate_formats = [
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y-%m-%d",
        "%d/%m/%y",
        "%d-%m-%y",
        "%d.%m.%Y",
    ]

    for fmt in candidate_formats:
        try:
            dt = datetime.strptime(value, fmt)
            return dt.strftime("%d/%m/%Y")
        except ValueError:
            continue

    return None
