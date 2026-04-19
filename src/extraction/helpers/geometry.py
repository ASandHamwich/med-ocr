"""Geometry helpers for OCR span bounding boxes."""

from typing import Iterable
from src.ocr.result import OCRSpan


def bbox_center(bbox: list[tuple[float, float]]) -> tuple[float, float]:
    """
    Compute the `(x, y)` center point of a polygon bounding box.

    Args:
        bbox (list[tuple[float, float]]): List of coordinate pairs (x, y).

    Returns:
        tuple[float, float]: Coordinate pair (x, y) of center point.
    """
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def bbox_bounds(bbox: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """
    Return bounding extents as `(x_min, y_min, x_max, y_max)`.

    Args:
        bbox (list[tuple[float, float]]): List of coordinate pairs (x, y).

    Returns:
        tuple[float, float, float, float]: Bounding box extents in coordinates.
    """
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def is_same_line(
    bbox1: list[tuple[float, float]],
    bbox2: list[tuple[float, float]],
    y_tolerance: float = 20.0,
) -> bool:
    """
    Check whether two boxes lie on roughly the same horizontal line.

    Args:
        bbox1 (list[tuple[float, float]]): List of coordinate pairs (x, y) for bbox1.
        bbox2 (list[tuple[float, float]]): List of coordinate pairs (x, y) for bbox2.
        y_tolerance (float): Allowed vertical center difference.

    Returns:
        bool: True if both boxes are roughly on the same line, else False.
    """
    _, y1 = bbox_center(bbox1)
    _, y2 = bbox_center(bbox2)
    return abs(y1 - y2) <= y_tolerance


def topmost_span(spans: list[OCRSpan]) -> OCRSpan | None:
    """
    Return the span nearest to the top of the page, ignoring spans without bbox.

    Args:
        spans (list[OCRSpan]): List of OCR span-like objects.

    Returns:
        OCRSpan | None: Topmost span object by y-min, or `None` if no bbox is available.
    """
    spans = [span for span in spans if span.bbox is not None]
    if not spans:
        return None
    return min(spans, key=lambda span: bbox_bounds(span.bbox)[1])


def top_region_spans(spans: list[OCRSpan], page_height: float, ratio: float = 0.25) -> list:
    """
    Return spans whose top edge lies in the top `ratio` region of the page.

    Args:
        spans (list[OCRSpan]): List of OCR span-like objects.
        page_height (float): Full page height in pixels/units.
        ratio (float): Fraction of page height defining the top region.

    Returns:
        list: Spans whose y-min is within the top region cutoff.
    """
    cutoff = page_height * ratio
    return [
        span for span in spans if span.bbox is not None and bbox_bounds(span.bbox)[1] <= cutoff
    ]


def bottom_region_spans(
    spans: Iterable, page_height: float, ratio: float = 0.25
) -> list:
    """
    Return spans whose top edge lies in the bottom `ratio` region of the page.

    Args:
        spans (Iterable): Iterable of OCR span-like objects.
        page_height (float): Full page height in pixels/units.
        ratio (float): Fraction of page height defining the bottom region.

    Returns:
        list: Spans whose y-min is within the bottom region cutoff.
    """
    cutoff = page_height * (1 - ratio)
    return [
        span for span in spans if span.bbox is not None and bbox_bounds(span.bbox)[1] >= cutoff
    ]
