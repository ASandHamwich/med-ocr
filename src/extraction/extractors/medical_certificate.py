import re

from src.ocr.result import OCRDocumentResult, OCRSpan
from src.extraction.extractors.base import BaseExtractor
from src.extraction.helpers.span_queries import (
    collect_all_spans,
    find_best_anchor,
    nearest_below_text,
    nearest_right_text,
)
from src.extraction.helpers.text_parsing import extract_date_from_text


class MedicalCertificateExtractor(BaseExtractor):
    """Extractor for medical-certificate fields from OCR results."""

    document_type = "medical_certificate"

    def extract(self, ocr_result: OCRDocumentResult) -> dict[str, str | None]:
        """
        Extract target medical-certificate fields from an OCR document result.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans and full text.

        Returns:
            dict[str, str | None]: Extracted field values keyed by canonical medical-certificate names.
        """
        spans = collect_all_spans(ocr_result)
        full_text = ocr_result.full_text

        return {
            "claimant_name": self._extract_claimant_name(spans),
            "claimant_address": self._extract_claimant_address(spans),
            "claimant_date_of_birth": self._extract_claimant_date_of_birth(
                spans, full_text
            ),
            "diagnosis_name": self._extract_diagnosis_name(spans),
            "discharge_date_time": self._extract_discharge_date(spans, full_text),
            "icd_code": self._extract_icd_code(spans, full_text),
            "provider_name": self._extract_provider_name(ocr_result),
            "submission_date_time": self._extract_submission_date(spans, full_text),
            "date_of_mc": self._extract_date_of_mc(spans, full_text),
            "mc_days": self._extract_mc_days(full_text),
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

    def _extract_claimant_address(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract claimant address using address-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Claimant address text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["address"])
        return (
            nearest_right_text(anchor, spans, max_dx=700.0)
            or nearest_below_text(anchor, spans, max_dy=180.0)
            if anchor
            else None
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

    def _extract_diagnosis_name(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract diagnosis name using diagnosis-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Diagnosis text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["diagnosis"])
        return (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)
            if anchor
            else None
        )

    def _extract_discharge_date(
        self,
        spans: list[OCRSpan],
        _full_text: str,
    ) -> str | None:
        """
        Extract discharge date from discharge-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            _full_text (str): Full OCR text (unused by this helper).

        Returns:
            str | None: Discharge date token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["discharge date", "discharge"])
        if anchor:
            text = (
                nearest_right_text(anchor, spans)
                or nearest_below_text(anchor, spans)
                or ""
            )
            return extract_date_from_text(text)
        return None

    def _extract_icd_code(
        self,
        spans: list[OCRSpan],
        _full_text: str,
    ) -> str | None:
        """
        Extract ICD code using ICD-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            _full_text (str): Full OCR text (unused by this helper).

        Returns:
            str | None: ICD code text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["icd code", "icd"])
        return (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)
            if anchor
            else None
        )

    def _extract_provider_name(self, ocr_result: OCRDocumentResult) -> str | None:
        """
        Extract provider name from the first non-title span on the first page.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans.

        Returns:
            str | None: Provider name text if found, else `None`.
        """
        if not ocr_result.pages:
            return None

        first_page = ocr_result.pages[0]
        for span in first_page.spans[:10]:
            if "medical certificate" not in span.text.lower():
                return span.text.strip()
        return None

    def _extract_submission_date(
        self,
        spans: list[OCRSpan],
        full_text: str,
    ) -> str | None:
        """
        Extract submission/admission date from anchors or fallback full text.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            full_text (str): Full OCR text for fallback date matching.

        Returns:
            str | None: Submission/admission date token if found, else `None`.
        """
        anchor = find_best_anchor(
            spans, ["submission date", "admission date", "admission"]
        )
        if anchor:
            text = (
                nearest_right_text(anchor, spans)
                or nearest_below_text(anchor, spans)
                or ""
            )
            return extract_date_from_text(text)
        return extract_date_from_text(full_text)

    def _extract_date_of_mc(
        self,
        spans: list[OCRSpan],
        full_text: str,
    ) -> str | None:
        """
        Extract date-of-MC from anchors or fallback full text.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            full_text (str): Full OCR text for fallback date matching.

        Returns:
            str | None: Date-of-MC token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["date of mc", "medical certificate date"])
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

    def _extract_mc_days(self, full_text: str) -> str | None:
        """
        Extract the stated number of medical-certificate leave days.

        Args:
            full_text (str): Full OCR text to scan for day-count patterns.

        Returns:
            str | None: Matched day-count digits as a string, else `None`.
        """
        match = re.search(r"\b(\d+)\s+day[s]?\b", full_text, flags=re.IGNORECASE)
        return match.group(1) if match else None
