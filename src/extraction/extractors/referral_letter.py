from __future__ import annotations

from src.ocr.result import OCRDocumentResult, OCRSpan
from src.extraction.extractors.base import BaseExtractor
from src.extraction.helpers.span_queries import (
    collect_all_spans,
    find_best_anchor,
    nearest_below_text,
    nearest_right_text,
)
from src.extraction.helpers.text_parsing import extract_money_from_text


class ReferralLetterExtractor(BaseExtractor):
    """Extractor for referral-letter fields from OCR results."""

    document_type = "referral_letter"

    def extract(self, ocr_result: OCRDocumentResult) -> dict[str, str | bool | None]:
        """
        Extract target referral-letter fields from an OCR document result.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans and full text.

        Returns:
            dict[str, str | bool | None]: Extracted field values keyed by canonical referral-letter field names.
        """
        spans = collect_all_spans(ocr_result)

        return {
            "claimant_name": self._extract_claimant_name(spans),
            "provider_name": self._extract_provider_name(ocr_result),
            "signature_presence": self._extract_signature_presence(ocr_result),
            "total_amount_paid": self._extract_total_amount_paid(spans),
            "total_approved_amount": self._extract_total_approved_amount(spans),
            "total_requested_amount": self._extract_total_requested_amount(spans),
        }

    def _extract_claimant_name(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract claimant name using name-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Claimant name text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["claimant name", "patient name", "name"])
        return (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)
            if anchor
            else None
        )

    def _extract_provider_name(self, ocr_result: OCRDocumentResult) -> str | None:
        """
        Extract provider name from the first non-empty span on the first page.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans.

        Returns:
            str | None: Provider name text if found, else `None`.
        """
        if not ocr_result.pages:
            return None

        first_page = ocr_result.pages[0]
        for span in first_page.spans[:10]:
            text = span.text.strip()
            if text:
                return text
        return None

    def _extract_signature_presence(self, ocr_result: OCRDocumentResult) -> bool:
        """
        Detect whether the document text indicates a signature is present.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing full text.

        Returns:
            bool: True when signature-related keywords are present, else False.
        """
        text = ocr_result.full_text.lower()
        return "signature" in text or "signed" in text

    def _extract_total_amount_paid(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract total amount paid near paid-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Parsed amount token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["total amount paid", "amount paid", "paid"])
        if not anchor:
            return None
        text = nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans) or ""
        return extract_money_from_text(text)

    def _extract_total_approved_amount(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract approved amount near approved-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Parsed approved amount token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["total approved amount", "approved amount", "approved"])
        if not anchor:
            return None
        text = nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans) or ""
        return extract_money_from_text(text)

    def _extract_total_requested_amount(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract requested amount near requested-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Parsed requested amount token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["total requested amount", "requested amount", "requested"])
        if not anchor:
            return None
        text = nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans) or ""
        return extract_money_from_text(text)
