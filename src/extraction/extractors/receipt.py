import re

from src.ocr.result import OCRDocumentResult, OCRLine, OCRSpan
from src.extraction.extractors.base import BaseExtractor
from src.extraction.helpers.span_queries import (
    collect_all_spans,
    find_best_anchor,
    nearest_below_text,
    nearest_right_text,
)
from src.extraction.helpers.text_parsing import (
    extract_date_from_text,
    extract_money_from_text,
    normalize_text,
)


class ReceiptExtractor(BaseExtractor):
    """Extractor for receipt-specific fields from OCR results."""

    document_type = "receipt"

    def extract(self, ocr_result: OCRDocumentResult) -> dict[str, str | None]:
        """
        Extract target receipt fields from an OCR document result.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans and full text.

        Returns:
            dict[str, str | None]: Extracted field values keyed by canonical receipt field names.
        """
        spans = collect_all_spans(ocr_result)
        lines = [line for page in ocr_result.pages for line in page.lines]
        full_text = ocr_result.full_text

        return {
            "claimant_name": self._extract_claimant_name(spans),
            "claimant_address": self._extract_claimant_address(spans),
            "claimant_date_of_birth": self._extract_claimant_date_of_birth(
                spans, full_text
            ),
            "provider_name": self._extract_provider_name(ocr_result),
            "tax_amount": self._extract_tax_amount(spans, lines),
            "total_amount": self._extract_total_amount(spans, lines),
        }

    def _extract_provider_name(self, ocr_result: OCRDocumentResult) -> str | None:
        """
        Extract the provider name from early top-of-page spans.

        This helper assumes that the provider name appears near the top of the receipt.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans.

        Returns:
            str | None: Provider name if found, else `None`.
        """
        if not ocr_result.pages:
            return None

        first_page = ocr_result.pages[0]
        spans: list[OCRSpan] = [span for span in first_page.spans if span.bbox is not None]

        if not spans:
            return None

        spans = sorted(
            spans,
            key=lambda span: min(point[1] for point in span.bbox)
            if span.bbox
            else float("inf"),
        )
        ignored_patterns = re.compile(
            r"\b(tax invoice|invoice|receipt|gst|subtotal|total)\b", re.IGNORECASE
        )

        for span in spans[:8]:
            if not ignored_patterns.search(span.text):
                return span.text.strip()

        return None

    @staticmethod
    def _line_contains_anchor(line: OCRLine, anchor: str) -> bool:
        """
        Check whether a normalized anchor phrase exists in the reconstructed line.

        Args:
            line (OCRLine): Reconstructed OCR line.
            anchor (str): Anchor phrase to search for.

        Returns:
            bool: `True` if the anchor phrase is found.
        """
        return normalize_text(anchor) in normalize_text(line.text)

    @staticmethod
    def _extract_rightmost_money_from_line(line: OCRLine) -> str | None:
        """
        Extract the rightmost money-like token from spans in one line.

        Args:
            line (OCRLine): Reconstructed OCR line.

        Returns:
            str | None: Rightmost money token, or `None` if missing.
        """
        candidates: list[tuple[float, str]] = []
        for span in line.spans:
            money = extract_money_from_text(span.text)
            if not money:
                continue
            if span.bbox is None:
                continue
            x_max = max(point[0] for point in span.bbox)
            candidates.append((x_max, money))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

        return extract_money_from_text(line.text)

    def _extract_amount_from_lines(
        self,
        lines: list[OCRLine],
        anchors: list[str],
    ) -> str | None:
        """
        Extract amount from the first anchor-matching line, preferring rightmost value.

        Args:
            lines (list[OCRLine]): Reconstructed lines across pages.
            anchors (list[str]): Anchor phrases ordered by priority.

        Returns:
            str | None: Extracted amount token, or `None` if not found.
        """
        for anchor in anchors:
            for line in lines:
                if not self._line_contains_anchor(line, anchor):
                    continue
                amount = self._extract_rightmost_money_from_line(line)
                if amount:
                    return amount
        return None

    def _extract_tax_amount(
        self,
        spans: list[OCRSpan],
        lines: list[OCRLine],
    ) -> str | None:
        """
        Extract the tax amount near `gst` or `tax` anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            lines (list[OCRLine]): Reconstructed OCR lines from the document.

        Returns:
            str | None: Parsed tax amount token, else `None`.
        """
        line_value = self._extract_amount_from_lines(
            lines,
            [
                "gst @",
                "gst@",
                "gst amount",
                "tax amount",
                "total gst",
            ],
        )
        if line_value:
            return line_value

        anchor = find_best_anchor(spans, ["gst", "tax"])
        if not anchor:
            return None

        text = (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans) or ""
        )
        return extract_money_from_text(text)

    def _extract_total_amount(
        self,
        spans: list[OCRSpan],
        lines: list[OCRLine],
    ) -> str | None:
        """
        Extract the total amount near total-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            lines (list[OCRLine]): Reconstructed OCR lines from the document.

        Returns:
            str | None: Parsed total amount token, else `None`.
        """
        line_value = self._extract_amount_from_lines(
            lines,
            [
                "total amount paid",
                "total charges after gst",
                "amount paid",
                "total amount",
            ],
        )
        if line_value:
            return line_value

        anchor = find_best_anchor(
            spans, ["total amount paid", "amount paid", "total amount", "total"]
        )
        if not anchor:
            return None

        text = (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans) or ""
        )
        return extract_money_from_text(text)

    def _extract_claimant_name(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract claimant name using name-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Claimant name text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["claimant name", "patient name", "name"])
        if not anchor:
            return None

        return nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)

    def _extract_claimant_address(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract claimant address using address-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Claimant address text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["claimant address", "address"])
        if not anchor:
            return None

        return nearest_right_text(anchor, spans, max_dx=700.0) or nearest_below_text(
            anchor, spans, max_dy=180.0
        )

    def _extract_claimant_date_of_birth(
        self,
        spans: list[OCRSpan],
        full_text: str,
    ) -> str | None:
        """
        Extract claimant date of birth from nearby anchors or fallback full text.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            full_text (str): Full OCR text for document-level fallback matching.

        Returns:
            str | None: Date-of-birth token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["date of birth", "dob"])
        if anchor:
            text = (
                nearest_right_text(anchor, spans)
                or nearest_below_text(anchor, spans)
                or ""
            )
            date = extract_date_from_text(text)
            if date:
                return date

        return extract_date_from_text(full_text)
