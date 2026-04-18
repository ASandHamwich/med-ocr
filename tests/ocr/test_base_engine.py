"""Unit tests for the shared OCR engine base class."""

from __future__ import annotations

from PIL import Image
import pytest

from src.ocr.engine.base import OCREngine
from src.ocr.result import OCRDocumentResult, OCRPageResult, OCRSpan


class DummyEngine(OCREngine):
    """Simple concrete engine for testing base class behavior."""

    name = "dummy"

    def __init__(self) -> None:
        self.page_calls: list[int] = []

    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        self.page_calls.append(page_number)
        span = OCRSpan(text=f"page-{page_number}", confidence=0.9, bbox=None)
        return OCRPageResult(
            page_number=page_number,
            full_text=span.text,
            spans=[span],
            avg_confidence=0.9,
            engine_name=self.name,
            width=image.size[0],
            height=image.size[1],
        )


def test_ocr_engine_is_abstract() -> None:
    with pytest.raises(TypeError):
        OCREngine()


def test_run_document_calls_run_page_with_1_based_page_numbers() -> None:
    engine = DummyEngine()
    pages = [Image.new("RGB", (20, 10)), Image.new("RGB", (30, 12)), Image.new("RGB", (40, 14))]

    result = engine.run_document(pages)

    assert engine.page_calls == [1, 2, 3]
    assert isinstance(result, OCRDocumentResult)
    assert len(result.pages) == 3
    assert [page.page_number for page in result.pages] == [1, 2, 3]
    assert result.full_text == "page-1\n\npage-2\n\npage-3"
    assert result.avg_confidence == pytest.approx(0.9)


def test_run_document_handles_empty_page_list() -> None:
    engine = DummyEngine()

    result = engine.run_document([])

    assert result.pages == []
    assert result.full_text == ""
    assert result.avg_confidence is None
