"""Unit tests for OCR span-to-line reconstruction."""

from __future__ import annotations

from src.ocr.line_reconstruction import reconstruct_lines_from_spans
from src.ocr.result import OCRPageResult, OCRSpan


def _bbox(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> list[tuple[float, float]]:
    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


def _span(
    text: str,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> OCRSpan:
    return OCRSpan(
        text=text,
        confidence=0.9,
        bbox=_bbox(x_min, y_min, x_max, y_max),
    )


def test_reconstruct_lines_groups_by_y_and_orders_left_to_right() -> None:
    spans = [
        _span("AMOUNT", 90, 102, 170, 122),
        _span("TOTAL", 20, 100, 80, 120),
        _span("$45.67", 260, 101, 340, 121),
        _span("PAID", 180, 99, 240, 119),
        _span("GST", 20, 150, 60, 170),
        _span("@", 70, 151, 80, 171),
        _span("$1.23", 260, 152, 320, 172),
    ]

    lines = reconstruct_lines_from_spans(spans, page_number=1)

    assert len(lines) == 2
    assert lines[0].text == "TOTAL AMOUNT PAID $45.67"
    assert [span.text for span in lines[0].spans] == ["TOTAL", "AMOUNT", "PAID", "$45.67"]
    assert lines[1].text == "GST @ $1.23"


def test_ocr_page_result_accepts_precomputed_lines() -> None:
    spans = [
        _span("TOTAL", 20, 100, 80, 120),
        _span("AMOUNT", 90, 101, 170, 121),
        _span("PAID", 180, 102, 240, 122),
        _span("$45.67", 260, 103, 340, 123),
    ]
    lines = reconstruct_lines_from_spans(spans, page_number=1)

    page = OCRPageResult(
        page_number=1,
        full_text="\n".join(span.text for span in spans),
        spans=spans,
        lines=lines,
        avg_confidence=0.9,
        engine_name="test",
        width=1000,
        height=1400,
    )

    assert len(page.lines) == 1
    assert page.lines[0].text == "TOTAL AMOUNT PAID $45.67"


def test_ocr_page_result_defaults_to_empty_lines_when_not_provided() -> None:
    spans = [
        _span("TOTAL", 20, 100, 80, 120),
        _span("$45.67", 260, 103, 340, 123),
    ]

    page = OCRPageResult(
        page_number=1,
        full_text="\n".join(span.text for span in spans),
        spans=spans,
        avg_confidence=0.9,
        engine_name="test",
        width=1000,
        height=1400,
    )

    assert isinstance(page.lines, list)
    assert page.lines == []
