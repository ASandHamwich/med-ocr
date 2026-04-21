"""Shared OCR result dataclasses used across engines, classification, and extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

Polygon = list[tuple[float, float]]


@dataclass
class OCRSpan:
    """One OCR text segment with optional confidence and polygon bbox."""

    text: str
    confidence: float | None
    bbox: Polygon | None


@dataclass
class OCRLine:
    """One reconstructed visual text line composed of OCR spans."""

    text: str
    spans: list[OCRSpan]
    bbox: Polygon
    page_number: int


@dataclass
class OCRPageResult:
    """OCR output for one page, including span- and line-level views."""

    page_number: int
    full_text: str
    spans: list[OCRSpan]
    avg_confidence: float | None
    engine_name: str
    width: int
    height: int
    lines: list[OCRLine] = field(default_factory=list)


@dataclass
class OCRDocumentResult:
    """OCR output for an entire document as an ordered list of pages."""

    pages: list[OCRPageResult]

    @property
    def full_text(self) -> str:
        """Return all page text joined with blank lines between pages."""
        return "\n\n".join(page.full_text for page in self.pages)

    @property
    def avg_confidence(self) -> float | None:
        """Return average span confidence across all pages, or `None` if unavailable."""
        confidences = [
            span.confidence
            for page in self.pages
            for span in page.spans
            if span.confidence is not None
        ]
        if not confidences:
            return None

        return sum(confidences) / len(confidences)
