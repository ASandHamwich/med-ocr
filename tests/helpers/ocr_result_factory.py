"""Factories for building OCR test objects consistently."""

from __future__ import annotations

from src.ocr.line_reconstruction import reconstruct_lines_from_spans
from src.ocr.result import OCRDocumentResult, OCRPageResult, OCRSpan


def make_bbox(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> list[tuple[float, float]]:
    """
    Build an axis-aligned polygon bbox for OCR tests.

    Args:
        x_min (float): Left bound.
        y_min (float): Top bound.
        x_max (float): Right bound.
        y_max (float): Bottom bound.

    Returns:
        list[tuple[float, float]]: Rectangle polygon in clockwise order.
    """
    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


def make_span(
    text: str,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    *,
    confidence: float = 0.95,
) -> OCRSpan:
    """
    Build an `OCRSpan` test object.

    Args:
        text (str): OCR text content.
        x_min (float): Left bound.
        y_min (float): Top bound.
        x_max (float): Right bound.
        y_max (float): Bottom bound.
        confidence (float): Span confidence score.

    Returns:
        OCRSpan: Constructed span object.
    """
    return OCRSpan(
        text=text,
        confidence=confidence,
        bbox=make_bbox(x_min, y_min, x_max, y_max),
    )


def make_page_result(
    spans: list[OCRSpan],
    *,
    page_number: int = 1,
    full_text: str | None = None,
    width: int = 1000,
    height: int = 1400,
    engine_name: str = "test",
) -> OCRPageResult:
    """
    Build an `OCRPageResult` with reconstructed lines for tests.

    Args:
        spans (list[OCRSpan]): Page spans.
        page_number (int): 1-based page number.
        full_text (str | None): Optional full-text override.
        width (int): Page width.
        height (int): Page height.
        engine_name (str): Engine name marker.

    Returns:
        OCRPageResult: Page result object with `lines` precomputed.
    """
    text = full_text if full_text is not None else "\n".join(span.text for span in spans)
    confidences = [span.confidence for span in spans if span.confidence is not None]
    avg_confidence = sum(confidences) / len(confidences) if confidences else None
    lines = reconstruct_lines_from_spans(spans, page_number=page_number)
    return OCRPageResult(
        page_number=page_number,
        full_text=text,
        spans=spans,
        avg_confidence=avg_confidence,
        engine_name=engine_name,
        width=width,
        height=height,
        lines=lines,
    )


def make_document_result(
    spans: list[OCRSpan],
    *,
    full_text: str | None = None,
    width: int = 1000,
    height: int = 1400,
) -> OCRDocumentResult:
    """
    Build a single-page `OCRDocumentResult` with reconstructed lines.

    Args:
        spans (list[OCRSpan]): Page spans.
        full_text (str | None): Optional full-text override.
        width (int): Page width.
        height (int): Page height.

    Returns:
        OCRDocumentResult: Document containing one page result.
    """
    return OCRDocumentResult(
        pages=[
            make_page_result(
                spans,
                full_text=full_text,
                width=width,
                height=height,
            )
        ]
    )
