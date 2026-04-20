"""Text normalization and value extraction helpers."""

import re


def normalize_text(text: str) -> str:
    """
    Uses RegEx to normalise text by
    - Lowercasing,
    - collapsing repeated whitespace, and
    - trimming outer spaces.

    Args:
        text (str): Text string input.

    Returns:
        str: Normalised text.
    """
    return re.sub(r"\s+", " ", text).strip().lower()


def extract_money_from_text(text: str) -> str | None:
    """
    Extract the strongest money-like token from text, if present.

    Args:
        text (str): Source text to scan.

    Returns:
        str | None: Best money-like match string, or `None` if no match exists.
    """
    if not text:
        return None

    matches = re.findall(
        r"(?:SGD\s*)?\$?\s*\d[\d,]*\.?\d{0,2}", text, flags=re.IGNORECASE
    )
    if not matches:
        return None

    # Prefer the longest/most specific money-like string.
    matches.sort(key=len, reverse=True)
    return matches[0].strip()


def extract_date_from_text(text: str) -> str | None:
    """
    Extract the first matching date token from supported common formats.

    Supported formats:
        - DD/MM/YYYY
        - DD-MM-YYYY
        - YYYY-MM-DD
        - DD/MM/YY
        - DD-Mon-YYYY  (e.g. 30-Nov-2022)  

    Args:
        text (str): Source text to scan.

    Returns:
        str | None: First detected date token, or `None` if no date is found.
    """
    if not text:
        return None

    patterns = [
        r"\b\d{2}/\d{2}/\d{4}\b",
        r"\b\d{2}-\d{2}-\d{4}\b",
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{2}/\d{2}/\d{2}\b",
        r"\b\d{2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4}\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(0)

    return None


def extract_name_like_text(text: str) -> str | None:
    """
    Return cleaned name-like text by collapsing whitespace, else `None`.

    Args:
        text (str): Source text candidate for a name-like field.

    Returns:
        str | None: Cleaned text if non-empty after normalization, else `None`.
    """
    if not text:
        return None

    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return None

    return cleaned