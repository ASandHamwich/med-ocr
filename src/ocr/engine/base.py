"""Base interfaces shared by concrete OCR engine adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from src.ocr.result import OCRDocumentResult, OCRPageResult


class OCREngine(ABC):
    """Common contract implemented by OCR engine adapters."""

    name: str

    @abstractmethod
    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        """
        Run OCR on a single page image.

        Args:
            image (Image.Image): Input page image.
            page_number (int): 1-based page index in the document.

        Returns:
            OCRPageResult: Structured OCR output for one page.
        """
        ...

    def run_document(self, pages: list[Image.Image]) -> OCRDocumentResult:
        """
        Run OCR over all pages in reading order.

        Args:
            pages (list[Image.Image]): Ordered page images.

        Returns:
            OCRDocumentResult: Aggregated multi-page OCR result.
        """
        return OCRDocumentResult(
            pages=[self.run_page(page, i + 1) for i, page in enumerate(pages)]
        )
