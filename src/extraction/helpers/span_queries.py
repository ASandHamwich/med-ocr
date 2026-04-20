"""Span lookup and proximity query helpers for OCR outputs."""

from src.ocr.result import OCRSpan, OCRDocumentResult
from src.extraction.helpers.geometry import bbox_bounds, bbox_center
from src.extraction.helpers.text_parsing import normalize_text


def find_spans_containing(spans: list[OCRSpan], keyword: str) -> list:
    """
    Find spans whose text contains the keyword after text normalization.

    Args:
        spans (list[OCRSpan]): List of OCR span-like objects with a text field.
        keyword (str): Keyword to search for.

    Returns:
        list: List of spans whose normalized text contains the normalized keyword.
    """
    keyword_n = normalize_text(keyword)
    matches = []
    for span in spans:
        if normalize_text(span.text).find(keyword_n) != -1:
            matches.append(span)
    return matches


def spans_right_of(
    anchor_span: OCRSpan,
    spans: list[OCRSpan],
    max_dx: float = 500.0,
    y_tolerance: float = 20.0,
) -> list[OCRSpan]:
    """
    Return spans located to the right of an anchor span on a similar line.

    Only spans within `max_dx` horizontal distance and `y_tolerance` vertical distance from the anchor are returned.

    Args:
        anchor_span (OCRSpan): Anchor OCR span-like object with a `bbox` field.
        spans (list[OCRSpan]): Candidate span-like objects.
        max_dx (float): Maximum horizontal distance from the anchor's right edge.
        y_tolerance (float): Maximum vertical center difference to be considered same line.

    Returns:
        list[OCRSpan]: Candidate spans sorted left-to-right by x-min.
    """
    if anchor_span.bbox is None:
        return []

    _, _, anchor_x_max, _ = bbox_bounds(anchor_span.bbox)
    _, anchor_y = bbox_center(anchor_span.bbox)

    candidates = []
    for span in spans:
        if span is anchor_span or span.bbox is None:
            continue

        span_x_min, _, _, _ = bbox_bounds(span.bbox)
        _, span_y = bbox_center(span.bbox)

        if (
            span_x_min >= anchor_x_max
            and abs(span_y - anchor_y) <= y_tolerance
            and (span_x_min - anchor_x_max) <= max_dx
        ):
            candidates.append(span)

    return sorted(candidates, key=lambda span: bbox_bounds(span.bbox)[0])


def spans_below(
    anchor_span: OCRSpan,
    spans: list[OCRSpan],
    max_dy: float = 120.0,
    x_overlap_tolerance: float = 80.0,
) -> list[OCRSpan]:
    """
    Return spans located below an anchor span with approximate x-overlap.

    Candidates must start below the anchor and remain within `max_dy`.

    Args:
        anchor_span (OCRSpan): Anchor OCR span-like object with a `bbox` field.
        spans (list[OCRSpan]): Candidate span-like objects.
        max_dy (float): Maximum vertical gap from the anchor's bottom edge.
        x_overlap_tolerance (float): Allowed x-axis overlap slack for column matching.

    Returns:
        list: Candidate spans sorted top-to-bottom by y-min.
    """
    if anchor_span.bbox is None:
        return []

    anchor_x_min, _, anchor_x_max, anchor_y_max = bbox_bounds(anchor_span.bbox)

    candidates = []
    for span in spans:
        if span is anchor_span or span.bbox is None:
            continue

        span_x_min, span_y_min, span_x_max, _ = bbox_bounds(span.bbox)

        overlaps_x = not (
            span_x_max < anchor_x_min - x_overlap_tolerance
            or span_x_min > anchor_x_max + x_overlap_tolerance
        )
        is_below = span_y_min >= anchor_y_max and (span_y_min - anchor_y_max) <= max_dy

        if overlaps_x and is_below:
            candidates.append(span)

    return sorted(candidates, key=lambda span: bbox_bounds(span.bbox)[1])


def nearest_right_text(
    anchor_span: OCRSpan,
    spans: list[OCRSpan],
    max_dx: float = 500.0,
    y_tolerance: float = 20.0,
) -> str | None:
    """
    Join text from right-side candidate spans, or return `None` if missing.

    Args:
        anchor_span (OCRSpan): Anchor OCR span-like object.
        spans (list[OCRSpan]): Candidate span-like objects.
        max_dx (float): Maximum horizontal distance for right-side candidates.
        y_tolerance (float): Vertical center tolerance for same-line matching.

    Returns:
        str | None: Concatenated right-side text if found, else `None`.
    """
    candidates = spans_right_of(
        anchor_span, spans, max_dx=max_dx, y_tolerance=y_tolerance
    )
    if not candidates:
        return None
    return " ".join(span.text.strip() for span in candidates if span.text.strip()) or None


def nearest_below_text(
    anchor_span: OCRSpan,
    spans: list[OCRSpan],
    max_dy: float = 120.0,
    x_overlap_tolerance: float = 80.0,
) -> str | None:
    """
    Join text from below-anchor candidate spans, or return `None` if missing.

    Args:
        anchor_span (OCRSpan): Anchor OCR span-like object.
        spans (list[OCRSpan]): Candidate span-like objects.
        max_dy (float): Maximum vertical distance below the anchor.
        x_overlap_tolerance (float): Allowed x-overlap slack for candidate matching.

    Returns:
        str | None: Concatenated below-anchor text if found, else `None`.
    """
    candidates = spans_below(
        anchor_span,
        spans,
        max_dy=max_dy,
        x_overlap_tolerance=x_overlap_tolerance,
    )
    if not candidates:
        return None
    return " ".join(span.text.strip() for span in candidates if span.text.strip()) or None


def collect_all_spans(ocr_document_result: OCRDocumentResult) -> list[OCRSpan]:
    """
    Flatten all page-level spans from an OCR document result into one list.

    Args:
        ocr_document_result (OCRDocumentResult): OCR document object exposing `.pages[*].spans`.

    Returns:
        list[OCRSpan]: Flat list of all spans across pages.
    """
    spans = []
    for page in ocr_document_result.pages:
        spans.extend(page.spans)
    return spans


def find_best_anchor(spans: list[OCRSpan], keywords: list[str]) -> OCRSpan | None:
    """
    Return the most specific anchor span matching any keyword.

    Keywords are tried in order; the first keyword that yields any hit wins.
    Among hits for the same keyword, the span with the shortest normalized text is preferred.
    Shorter label spans are less likely to be value spans that happen to contain the keyword as a substring.

    Args:
        spans (list[OCRSpan]): List of OCR span-like objects.
        keywords (list[str]): Anchor keywords in priority order (most specific first).

    Returns:
        OCRSpan | None: Best matching span object, or `None` if no keyword match exists.
    """
    for keyword in keywords:
        hits = find_spans_containing(spans, keyword)
        if hits:
            hits.sort(key=lambda span: len(normalize_text(span.text)))
            return hits[0]

    return None