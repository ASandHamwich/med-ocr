"""Shared line reconstruction helpers for OCR span outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from src.ocr.result import OCRLine, OCRSpan


@dataclass
class _LineCluster:
    """Temporary cluster container used while grouping spans into lines."""

    center_y: float
    spans: list[OCRSpan] = field(default_factory=list)


def _bbox_bounds(bbox: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """
    Return axis-aligned bounds for a polygon bbox.

    Args:
        bbox (list[tuple[float, float]]): Polygon coordinates.

    Returns:
        tuple[float, float, float, float]: `(x_min, y_min, x_max, y_max)`.
    """
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_center_y(bbox: list[tuple[float, float]]) -> float:
    """
    Return the vertical center (`y`) of a polygon bbox.

    Args:
        bbox (list[tuple[float, float]]): Polygon coordinates.

    Returns:
        float: Vertical center coordinate.
    """
    _, y_min, _, y_max = _bbox_bounds(bbox)
    return (y_min + y_max) / 2.0


def _bbox_height(bbox: list[tuple[float, float]]) -> float:
    """
    Return bbox height with a minimum of `1.0`.

    Args:
        bbox (list[tuple[float, float]]): Polygon coordinates.

    Returns:
        float: Height of the bbox.
    """
    _, y_min, _, y_max = _bbox_bounds(bbox)
    return max(1.0, y_max - y_min)


def _merge_bboxes(spans: list[OCRSpan]) -> list[tuple[float, float]]:
    """
    Merge span bboxes into one enclosing axis-aligned rectangle.

    Args:
        spans (list[OCRSpan]): OCR spans with optional bboxes.

    Returns:
        list[tuple[float, float]]: Rectangle polygon for the merged bounds.
    """
    boxes = [span.bbox for span in spans if span.bbox is not None]
    if not boxes:
        return []

    x_mins, y_mins, x_maxs, y_maxs = [], [], [], []
    for bbox in boxes:
        x_min, y_min, x_max, y_max = _bbox_bounds(bbox)
        x_mins.append(x_min)
        y_mins.append(y_min)
        x_maxs.append(x_max)
        y_maxs.append(y_max)

    return [
        (min(x_mins), min(y_mins)),
        (max(x_maxs), min(y_mins)),
        (max(x_maxs), max(y_maxs)),
        (min(x_mins), max(y_maxs)),
    ]


def reconstruct_lines_from_spans(
    spans: list[OCRSpan],
    *,
    page_number: int,
    y_tolerance: float | None = None,
) -> list[OCRLine]:
    """
    Reconstruct visual OCR lines from span-level OCR output.

    Spans are clustered by approximate vertical alignment (y-center),
    ordered left-to-right within each cluster, and merged into line objects.

    Args:
        spans (list[OCRSpan]): Span-level OCR output for one page.
        page_number (int): 1-based page number for produced lines.
        y_tolerance (float | None): Optional absolute y-center tolerance for
            clustering. When omitted, a dynamic tolerance based on median span
            height is used.

    Returns:
        list[OCRLine]: Reconstructed lines sorted top-to-bottom.
    """
    # Ignore empty/invalid spans up front to keep clustering logic deterministic.
    eligible = [
        span
        for span in spans
        if span.bbox is not None and span.text and span.text.strip()
    ]
    if not eligible:
        return []

    heights = [_bbox_height(span.bbox) for span in eligible if span.bbox is not None]
    tolerance = (
        y_tolerance
        if y_tolerance is not None
        # Auto tolerance scales with typical text height, then clamped to avoid
        # over-merging large layouts and over-splitting compact scans.
        else max(8.0, min(25.0, median(heights) * 0.6))
        if heights
        else 12.0
    )

    # Process spans top-to-bottom (with x tiebreaker) for stable cluster assignment.
    sorted_spans = sorted(
        eligible,
        key=lambda span: (_bbox_center_y(span.bbox), _bbox_bounds(span.bbox)[0]),
    )

    clusters: list[_LineCluster] = []

    for span in sorted_spans:
        span_y = _bbox_center_y(span.bbox)
        assigned_cluster = None

        # First-fit strategy: assign to the first existing line cluster whose
        # center_y is close enough to this span's center.
        for cluster in clusters:
            if abs(span_y - cluster.center_y) <= tolerance:
                assigned_cluster = cluster
                break

        if assigned_cluster is None:
            # No compatible cluster -> start a new line cluster.
            clusters.append(_LineCluster(center_y=span_y, spans=[span]))
        else:
            assigned_cluster.spans.append(span)
            # Recompute cluster center so later spans compare against updated
            # line position, improving robustness on slightly slanted lines.
            assigned_cluster.center_y = sum(
                _bbox_center_y(s.bbox)
                for s in assigned_cluster.spans
                if s.bbox is not None
            ) / len(assigned_cluster.spans)

    lines: list[OCRLine] = []

    for cluster in clusters:
        # Within each line cluster, restore reading order from left to right.
        ordered_spans = sorted(
            cluster.spans,
            key=lambda span: _bbox_bounds(span.bbox)[0],
        )
        line_text = " ".join(
            span.text.strip() for span in ordered_spans if span.text.strip()
        )
        if not line_text:
            continue

        lines.append(
            OCRLine(
                text=line_text,
                spans=ordered_spans,
                # Line bbox is the minimal axis-aligned box enclosing all spans.
                bbox=_merge_bboxes(ordered_spans),
                page_number=page_number,
            )
        )

    # Final output order is top-to-bottom for downstream extraction logic.
    return sorted(
        lines,
        key=lambda line: _bbox_bounds(line.bbox)[1] if line.bbox else float("inf"),
    )
