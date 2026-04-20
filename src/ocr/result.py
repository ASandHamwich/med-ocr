from dataclasses import dataclass, field

@dataclass
class OCRSpan:
    """
    Dataclass representing a single OCR text segment with optional confidence score and polygon bbox.
    """
    text: str
    confidence: float | None
    bbox: list[tuple[float, float]] | None


@dataclass
class OCRLine:
    """
    Dataclass representing one reconstructed OCR text line.
    """

    text: str
    spans: list[OCRSpan]
    bbox: list[tuple[float, float]]
    page_number: int


@dataclass
class OCRPageResult:
    """
    OCR output for one page, including text, spans, and page metadata.
    """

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
    """
    OCR output for an entire document as a list of per-page results.
    """

    pages: list[OCRPageResult]

    @property
    def full_text(self) -> str:
        """
        Return all page text joined with blank lines between pages.
        """
        return "\n\n".join(page.full_text for page in self.pages)

    @property
    def avg_confidence(self) -> float | None:
        """
        Return average span confidence across all pages, or `None` if unavailable.
        """
        confidences = [
            span.confidence
            for page in self.pages
            for span in page.spans
            if span.confidence is not None
        ]
        if not confidences:
            return None
        
        return sum(confidences) / len(confidences)
