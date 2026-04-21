"""Normalization helpers used by evaluation comparisons."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_LEADING_ARTIFACT_RE = re.compile(r"^[\s\"'`:;,.|]+")
_TRAILING_ARTIFACT_RE = re.compile(r"[\s\"'`:;,.|]+$")
_NON_NAME_CHARS_RE = re.compile(r"[^a-z\s'\-\.]")
_AMOUNT_RE = re.compile(r"-?\d+(?:\.\d+)?")

_TRANSLATION_TABLE = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "—": "-",
        "–": "-",
    }
)


def _clean_base_text(value: Any) -> str | None:
    """
    Apply shared cleanup used by text-like normalizers.

    Args:
        value (Any): Raw value that may contain OCR punctuation artifacts.

    Returns:
        str | None: Normalized lowercase text or `None` when empty.
    """
    if value is None:
        return None

    text = str(value).translate(_TRANSLATION_TABLE).strip().lower()
    text = _LEADING_ARTIFACT_RE.sub("", text)
    text = _TRAILING_ARTIFACT_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text or None


def normalize_text(value: Any) -> str | None:
    """
    Normalize free-form text for robust evaluation matching.

    Normalization is intentionally lightweight: it removes punctuation artifacts
    and spacing noise so semantically-equal outputs do not fail evaluation.

    Args:
        value (Any): Raw text-like value.

    Returns:
        str | None: Normalized text suitable for generic comparison.
    """
    return _clean_base_text(value)


def normalize_name(value: Any) -> str | None:
    """
    Normalize person/provider names for comparison.

    Name normalization preserves apostrophes, hyphens, and periods while
    removing unrelated OCR artifacts.

    Args:
        value (Any): Raw name-like value.

    Returns:
        str | None: Canonicalized name string or `None`.
    """
    text = _clean_base_text(value)
    if text is None:
        return None

    text = _NON_NAME_CHARS_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text or None


def normalize_amount(value: Any) -> str | None:
    """
    Normalize numeric amounts to a canonical decimal string.

    Examples:
    - `"S$ 49.28"` -> `"49.28"`
    - `"(49.25)"` -> `"-49.25"`

    Args:
        value (Any): Raw amount value or number.

    Returns:
        str | None: Canonical decimal-string representation.
    """
    if value is None:
        return None

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.2f}"

    text = _clean_base_text(value)
    if text is None:
        return None

    is_negative = text.startswith("(") and text.endswith(")")
    cleaned = (
        text.replace("s$", "")
        .replace("sgd", "")
        .replace("$", "")
        .replace(",", "")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "")
    )
    match = _AMOUNT_RE.search(cleaned)
    if match is None:
        return text

    amount = float(match.group(0))
    if is_negative:
        amount = -abs(amount)
    return f"{amount:.2f}"


def normalize_date(value: Any) -> str | None:
    """
    Normalize date or datetime text to ISO-like string forms.

    Args:
        value (Any): Raw date/datetime input.

    Returns:
        str | None:
            - `YYYY-MM-DD` for date-only values.
            - `YYYY-MM-DD HH:MM` for datetime values.
    """
    if value is None:
        return None

    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")

    raw = str(value).translate(_TRANSLATION_TABLE).strip()
    raw = _LEADING_ARTIFACT_RE.sub("", raw)
    raw = _TRAILING_ARTIFACT_RE.sub("", raw)
    raw = _WHITESPACE_RE.sub(" ", raw)
    if not raw:
        return None

    patterns: list[tuple[str, bool]] = [
        ("%Y-%m-%d", False),
        ("%Y/%m/%d", False),
        ("%d-%m-%Y", False),
        ("%d/%m/%Y", False),
        ("%d-%b-%Y", False),
        ("%d-%B-%Y", False),
        ("%d-%b-%Y %H:%M", True),
        ("%d-%b-%Y %I:%M%p", True),
        ("%d/%m/%Y %H:%M", True),
        ("%Y-%m-%d %H:%M", True),
        ("%Y-%m-%d %H:%M:%S", True),
    ]

    # Some OCR outputs uppercase month names (`04-JAN-2023`) and others title
    # case; we try both before falling back to generic text normalization.
    candidates = [raw, raw.upper(), raw.title()]
    for candidate in candidates:
        for pattern, has_time in patterns:
            try:
                parsed = datetime.strptime(candidate, pattern)
            except ValueError:
                continue
            if has_time:
                return parsed.strftime("%Y-%m-%d %H:%M")
            return parsed.strftime("%Y-%m-%d")

    return normalize_text(raw)
