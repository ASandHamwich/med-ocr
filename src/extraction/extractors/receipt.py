"""Receipt-specific field extraction heuristics over OCR spans and lines."""

from __future__ import annotations

import re

from src.extraction.extractors.base import BaseExtractor, RawExtraction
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
from src.ocr.result import OCRDocumentResult, OCRLine, OCRSpan


class ReceiptExtractor(BaseExtractor):
    """Extractor for receipt-specific fields from OCR results."""

    document_type = "receipt"
    _PATIENT_ID_LINE_RE = re.compile(
        r"\bpatient\s+id(?:\s+no\.?)?\b",
        flags=re.IGNORECASE,
    )
    _NAME_BLOCKLIST = {
        "patient",
        "id",
        "no",
        "qty",
        "description",
        "gst",
        "total",
        "invoice",
        "date",
        "pay",
        "by",
        "visit",
        "tax",
        "amount",
    }
    _ADDRESS_MARKER_RE = re.compile(
        r"\b(st|street|rd|road|ave|avenue|dr|drive|ln|lane|blk|unit|crescent|way|terrace)\b",
        flags=re.IGNORECASE,
    )

    def extract(self, ocr_result: OCRDocumentResult) -> RawExtraction:
        """
        Extract target receipt fields from an OCR document result.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans and full text.

        Returns:
            RawExtraction: Extracted field values keyed by canonical receipt field names.
        """
        spans = collect_all_spans(ocr_result)
        lines = [line for page in ocr_result.pages for line in page.lines]
        full_text = ocr_result.full_text
        block_name, block_address = self._extract_patient_block_identity(lines)

        return {
            "claimant_name": block_name or self._extract_claimant_name(spans),
            "claimant_address": block_address or self._extract_claimant_address(spans),
            "claimant_date_of_birth": self._extract_claimant_date_of_birth(
                spans, full_text
            ),
            "provider_name": self._extract_provider_name(ocr_result),
            "tax_amount": self._extract_tax_amount(spans, lines),
            "total_amount": self._extract_total_amount(spans, lines),
        }

    def _extract_patient_block_identity(
        self,
        lines: list[OCRLine],
    ) -> tuple[str | None, str | None]:
        """
        Extract claimant name/address from the local patient-id line block.

        The expected layout is:
        - line containing `PATIENT ID` label
        - following lines contain claimant name then address

        Args:
            lines (list[OCRLine]): Reconstructed OCR lines across pages.

        Returns:
            tuple[str | None, str | None]: `(claimant_name, claimant_address)`.
        """
        for index, line in enumerate(lines):
            if not self._PATIENT_ID_LINE_RE.search(normalize_text(line.text)):
                continue

            lookahead_lines = lines[index + 1 : index + 5]
            name: str | None = None
            address: str | None = None

            for candidate in lookahead_lines:
                text = candidate.text.strip()
                if not text:
                    continue

                if name is None:
                    trimmed_name = self._extract_name_from_line(candidate)
                    if trimmed_name and self._looks_like_person_name(trimmed_name):
                        name = trimmed_name
                        continue

                if name is None and self._looks_like_person_name(text):
                    name = text
                    continue

                if (
                    name is not None
                    and address is None
                    and self._looks_like_address(text)
                ):
                    address = text
                    break

            if name or address:
                return name, address

        return None, None

    def _extract_name_from_line(self, line: OCRLine) -> str | None:
        """
        Build claimant name from left-most name-like spans in one line.

        Args:
            line (OCRLine): Candidate OCR line.

        Returns:
            str | None: Trimmed claimant name, or `None` when unavailable.
        """
        if not line.spans:
            return None

        sorted_spans = sorted(
            line.spans,
            key=lambda span: (
                min(point[0] for point in span.bbox) if span.bbox else float("inf")
            ),
        )

        name_chunks: list[str] = []
        for span in sorted_spans:
            chunk = span.text.strip()
            if not chunk:
                continue

            if not self._looks_like_name_span(chunk):
                if name_chunks:
                    break
                continue

            name_chunks.append(chunk)

        if not name_chunks:
            return None

        return " ".join(name_chunks).strip()

    def _looks_like_name_span(self, text: str) -> bool:
        """
        Check whether a span fragment is likely part of a person's name.

        Args:
            text (str): Candidate span text.

        Returns:
            bool: `True` if the span resembles a name fragment.
        """
        stripped = text.strip()
        if not stripped:
            return False

        if re.fullmatch(r"[\W_]+", stripped):
            return False

        if re.search(r"\d", stripped):
            return False

        if re.search(r"[^A-Za-z .'\-]", stripped):
            return False

        normalized_tokens = normalize_text(stripped).split()
        if any(token in self._NAME_BLOCKLIST for token in normalized_tokens):
            return False

        alpha_tokens = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)?", stripped)
        if not alpha_tokens:
            return False

        if len(alpha_tokens) == 1 and len(alpha_tokens[0]) <= 1:
            return False

        if re.fullmatch(r"[A-Za-z]\.?", stripped):
            return False

        return True

    def _looks_like_person_name(self, text: str) -> bool:
        """
        Heuristic check for whether text resembles a person name.

        Args:
            text (str): Candidate line text.

        Returns:
            bool: `True` when text likely represents a claimant name.
        """
        normalized = normalize_text(text)
        if not normalized:
            return False

        if any(token in normalized.split() for token in self._NAME_BLOCKLIST):
            return False

        if extract_money_from_text(text):
            return False

        digits_count = len(re.findall(r"\d", text))
        if digits_count > 1:
            return False

        name_tokens = re.findall(r"[A-Za-z][A-Za-z'\-]*", text)
        if len(name_tokens) < 2 or len(name_tokens) > 4:
            return False

        letters_count = len(re.findall(r"[A-Za-z]", text))
        if letters_count == 0:
            return False

        non_space_chars = len(re.sub(r"\s+", "", text))
        alpha_ratio = letters_count / max(1, non_space_chars)
        return alpha_ratio >= 0.6

    def _looks_like_address(self, text: str) -> bool:
        """
        Heuristic check for whether text resembles an address line.

        Args:
            text (str): Candidate line text.

        Returns:
            bool: `True` when text likely represents an address.
        """
        normalized = normalize_text(text)
        if not normalized:
            return False

        if any(token in normalized.split() for token in self._NAME_BLOCKLIST):
            return False

        has_digits = bool(re.search(r"\d", text))
        has_letters = bool(re.search(r"[A-Za-z]", text))
        if not (has_digits and has_letters):
            return False

        has_address_symbol = bool(re.search(r"[#/\-]", text))
        has_street_marker = bool(self._ADDRESS_MARKER_RE.search(text))

        return has_address_symbol or has_street_marker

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
        spans: list[OCRSpan] = [
            span for span in first_page.spans if span.bbox is not None
        ]

        if not spans:
            return None

        spans = sorted(
            spans,
            key=lambda span: (
                min(point[1] for point in span.bbox) if span.bbox else float("inf")
            ),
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
