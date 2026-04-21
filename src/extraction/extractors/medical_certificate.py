"""Medical-certificate field extraction heuristics over OCR output."""

from __future__ import annotations

import re

from src.extraction.extractors.base import BaseExtractor, RawExtraction
from src.extraction.helpers.span_queries import (
    collect_all_spans,
    find_best_anchor,
    nearest_below_text,
    nearest_right_text,
)
from src.extraction.helpers.text_parsing import extract_date_from_text, normalize_text
from src.ocr.result import OCRDocumentResult, OCRSpan


class MedicalCertificateExtractor(BaseExtractor):
    """Extractor for medical-certificate fields from OCR results."""

    document_type = "medical_certificate"

    _INLINE_LABEL_RE = re.compile(
        r"^(?:claimant\s+name|patient\s+name|name)\s*[:\-]\s*",
        flags=re.IGNORECASE,
    )

    def extract(self, ocr_result: OCRDocumentResult) -> RawExtraction:
        """
        Extract target medical-certificate fields from an OCR document result.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans and full text.

        Returns:
            RawExtraction: Extracted field values keyed by canonical medical-certificate names.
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
            "discharge_date_time": self._extract_discharge_date(spans),
            "icd_code": self._extract_icd_code(spans),
            "provider_name": self._extract_provider_name(spans),
            "submission_date_time": self._extract_submission_date(spans, full_text),
            "date_of_mc": self._extract_date_of_mc(spans, full_text),
            "mc_days": self._extract_mc_days(full_text),
        }

    def _extract_claimant_name(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract claimant name using name-related anchor labels.

        Tries to strip inline label prefixes (e.g. "NAME: JOHN DOE" → "JOHN DOE")
        before falling back to spatial neighbour lookup.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Claimant name text if found, else `None`.
        """
        # "name:" (with colon) matches "NAME: JOHN DOE" but not "NAME/DESIGNATION/MCR NO".
        anchor = find_best_anchor(spans, ["patient name", "claimant name", "name:"])
        if not anchor:
            return None

        inline = self._INLINE_LABEL_RE.sub("", anchor.text).strip()
        if inline and normalize_text(inline) != normalize_text(anchor.text):
            return inline

        return nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)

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
    ) -> str | None:
        """
        Extract discharge date from discharge-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Discharge date token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["discharged on", "discharge date", "discharge"])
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
    ) -> str | None:
        """
        Extract ICD code using ICD-related anchor labels.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: ICD code text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["icd code", "icd"])
        return (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)
            if anchor
            else None
        )

    def _extract_provider_name(self, spans: list[OCRSpan]) -> str | None:
        """
        Extract provider name using the HOSPITAL/CLINIC anchor label.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Provider name text if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["hospital/clinic", "hospital", "clinic"])
        if anchor:
            anchor_text_n = normalize_text(anchor.text)
            if anchor_text_n in {"hospital/clinic", "hospital", "clinic"}:
                # Header-style label; provider is usually immediately below.
                below = nearest_below_text(anchor, spans)
                if below:
                    return below
            elif anchor.text.strip():
                # Value-like anchor ("General Hospital", "Sunrise Clinic").
                return anchor.text.strip()

        ignored_patterns = re.compile(
            r"\b(medical certificate|certificate|date|diagnosis|address|claimant)\b",
            flags=re.IGNORECASE,
        )
        for span in spans[:10]:
            text = span.text.strip()
            if text and not ignored_patterns.search(text):
                return text
        return None

    def _extract_submission_date(
        self,
        spans: list[OCRSpan],
        full_text: str,
    ) -> str | None:
        """
        Extract submission/admission date from anchor labels only.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.

        Returns:
            str | None: Submission/admission date token if found, else `None`.
        """
        anchor = find_best_anchor(
            spans, ["admitted on", "submission date", "admission date", "admission"]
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
        Extract date-of-MC from the DATE anchor near the provider signature block.

        Args:
            spans (list[OCRSpan]): OCR spans from the document.
            full_text (str): Full OCR text for fallback date matching.

        Returns:
            str | None: Date-of-MC token if found, else `None`.
        """
        anchor = find_best_anchor(spans, ["date of mc", "medical certificate date", "date"])
        if anchor:
            text = (
                nearest_right_text(anchor, spans)
                or nearest_below_text(anchor, spans, x_overlap_tolerance=150.0)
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
