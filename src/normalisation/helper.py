"""Normalization helpers for cleaned API output fields."""

from datetime import datetime
import re


def normalize_text(value: str | None) -> str | None:
    """
    Normalize free-form text by collapsing whitespace and trimming edges.

    Args:
        value (str | None): Raw text value.

    Returns:
        str | None: Normalized text, or `None` if input is empty/`None`.
    """
    if value is None:
        return None

    value = re.sub(r"\s+", " ", value).strip()
    return value or None


def normalize_provider_name(value: str | None) -> str | None:
    """
    Normalize provider name text and strip known organization prefix text.

    Args:
        value (str | None): Raw provider name text.

    Returns:
        str | None: Normalized provider name, or `None` if no usable text remains.
    """
    value = normalize_text(value)
    if value is None:
        return None

    value = value.replace("Fullerton Health", "").strip()
    value = re.sub(r"\s+", " ", value).strip()
    return value or None


def normalize_int(value: str | None) -> int | None:
    """
    Extract the first integer-like token from text and return it as `int`.

    Args:
        value (str | None): Raw text containing a numeric token.

    Returns:
        int | None: Parsed integer value, or `None` if no digits are found.
    """
    if value is None:
        return None

    match = re.search(r"\d+", value)
    if not match:
        return None

    return int(match.group(0))


def normalize_money_to_int(value: str | None) -> int | None:
    """
    Normalize money-like text into an integer by stripping non-digit characters.

    Args:
        value (str | None): Raw money text (for example `$3,000.00` or `12.50`).

    Returns:
        int | None: Digits-only integer form, or `None` if no digits are found.
    """
    if value is None:
        return None

    digits = re.sub(r"[^0-9]", "", value)
    if not digits:
        return None

    return int(digits)


def normalize_date(value: str | None) -> str | None:
    """
    Parse a supported date format and normalize it to `DD/MM/YYYY`.

    Args:
        value (str | None): Raw date text.

    Returns:
        str | None: Normalized date string in `DD/MM/YYYY`, or `None` if parsing fails.
    """
    if value is None:
        return None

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
