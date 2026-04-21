"""Base interface for document-specific extraction implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.ocr.result import OCRDocumentResult

ExtractionValue = str | bool | int | float | None
RawExtraction = dict[str, ExtractionValue]


class BaseExtractor(ABC):
    """Contract for extracting raw fields from a normalized OCR document result."""

    document_type: str

    @abstractmethod
    def extract(self, ocr_result: OCRDocumentResult) -> RawExtraction:
        """
        Extract raw field values from OCR output.

        Args:
            ocr_result (OCRDocumentResult): OCR output from the previous pipeline stage.

        Returns:
            RawExtraction: Raw values before normalization.
        """
        ...
