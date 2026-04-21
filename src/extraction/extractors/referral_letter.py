"""Referral-letter field extraction heuristics and signature detection."""

from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

from src.extraction.extractors.base import BaseExtractor, RawExtraction
from src.extraction.helpers.geometry import bbox_bounds
from src.extraction.helpers.span_queries import (
    collect_all_spans,
    find_best_anchor,
    nearest_below_text,
    nearest_right_text,
)
from src.extraction.helpers.text_parsing import extract_money_from_text, normalize_text
from src.ocr.result import OCRDocumentResult, OCRLine, OCRPageResult, OCRSpan
from src.utils.image_handling import ensure_grayscale, pil_to_np


class ReferralLetterExtractor(BaseExtractor):
    """Extractor for referral-letter fields from OCR results."""

    document_type = "referral_letter"
    _IDENTITY_LINE_RE = re.compile(
        r"(?:\bpatient\s*(?:id|ic)\b|\bid\b\s*:|\bic\b\s*:)",
        flags=re.IGNORECASE,
    )
    _LABELLED_NAME_RE = re.compile(
        r"^\s*[A-Za-z]{1,12}\s*[:\-]\s*(?P<value>[A-Za-z][A-Za-z .'\-]{2,})\s*$",
        flags=re.IGNORECASE,
    )
    _SIGNOFF_HINT_RE = re.compile(
        r"\b(kind regards|regards|best regards|yours sincerely|sincerely)\b",
        flags=re.IGNORECASE,
    )
    _NON_NAME_TOKENS = {
        "id",
        "ic",
        "dob",
        "date",
        "tel",
        "fax",
        "dear",
        "regards",
        "kind",
        "healthway",
        "screening",
        "centrepoint",
        "road",
        "street",
    }
    _SIGNATURE_MIN_PAGE_SIDE = 120
    _SIGNATURE_SEARCH_START_RATIO = 0.62
    _SIGNATURE_SEARCH_END_RATIO = 0.95
    _SIGNATURE_MIN_ROI_HEIGHT_RATIO = 0.12
    _TEXT_MASK_PAD = 4
    _MIN_CANDIDATE_PIXELS = 120
    _COMPONENT_AREA_MIN = 80
    _COMPONENT_AREA_MAX = 8000
    _COMPONENT_WIDTH_MIN = 24
    _COMPONENT_HEIGHT_MIN = 6
    _COMPONENT_ASPECT_RATIO_MIN = 1.8
    _COMPONENT_DENSITY_MAX = 0.55
    _MIN_SIGNATURE_COMPONENTS = 1

    def extract(self, ocr_result: OCRDocumentResult) -> RawExtraction:
        """
        Extract target referral-letter fields from an OCR document result.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans and full text.

        Returns:
            RawExtraction: Extracted field values keyed by canonical referral-letter field names.
        """
        return self._extract_fields(ocr_result, pages=None)

    def extract_with_pages(
        self,
        ocr_result: OCRDocumentResult,
        pages: list[Image.Image],
    ) -> RawExtraction:
        """
        Extract referral-letter fields with optional page-image heuristics.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page spans, lines, and full text.
            pages (list[Image.Image]): Preprocessed page images aligned with OCR page order.

        Returns:
            RawExtraction: Extracted field values keyed by canonical referral-letter field names.
        """
        return self._extract_fields(ocr_result, pages=pages)

    def _extract_fields(
        self,
        ocr_result: OCRDocumentResult,
        pages: list[Image.Image] | None,
    ) -> RawExtraction:
        """
        Build the full referral extraction payload.

        Args:
            ocr_result (OCRDocumentResult): OCR document result.
            pages (list[Image.Image] | None): Optional page images for image-based heuristics.

        Returns:
            RawExtraction: Extracted field values.
        """
        spans = collect_all_spans(ocr_result)
        lines = [line for page in ocr_result.pages for line in page.lines]

        return {
            "claimant_name": self._extract_claimant_name(ocr_result, spans, lines),
            "provider_name": self._extract_provider_name(ocr_result),
            "signature_presence": self._extract_signature_presence(ocr_result, pages),
            "total_amount_paid": self._extract_total_amount_paid(spans),
            "total_approved_amount": self._extract_total_approved_amount(spans),
            "total_requested_amount": self._extract_total_requested_amount(spans),
        }

    def _extract_claimant_name(
        self,
        ocr_result: OCRDocumentResult,
        spans: list[OCRSpan],
        lines: list[OCRLine],
    ) -> str | None:
        """
        Extract claimant name using name-related anchor labels.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing page metadata.
            spans (list[OCRSpan]): OCR spans from the document.
            lines (list[OCRLine]): Reconstructed OCR lines from the document.

        Returns:
            str | None: Claimant name text if found, else `None`.
        """
        name_from_identity_block = self._extract_claimant_name_from_identity_block(
            ocr_result,
            lines,
        )
        if name_from_identity_block:
            return name_from_identity_block

        anchor = find_best_anchor(spans, ["claimant name", "patient name", "name"])
        return (
            nearest_right_text(anchor, spans) or nearest_below_text(anchor, spans)
            if anchor
            else None
        )

    def _extract_claimant_name_from_identity_block(
        self,
        ocr_result: OCRDocumentResult,
        lines: list[OCRLine],
    ) -> str | None:
        """
        Extract claimant name from upper-page identity block lines (ID/IC neighborhood).

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing pages and heights.
            lines (list[OCRLine]): Reconstructed OCR lines across pages.

        Returns:
            str | None: Name-like claimant text when a confident match is found.
        """
        if not ocr_result.pages:
            return None

        first_page = ocr_result.pages[0]
        top_cutoff = first_page.height * 0.55

        first_page_lines = [
            line
            for line in lines
            if line.page_number == first_page.page_number and line.bbox
        ]
        first_page_lines = sorted(first_page_lines, key=lambda line: bbox_bounds(line.bbox)[1])

        top_lines = [
            line for line in first_page_lines if bbox_bounds(line.bbox)[1] <= top_cutoff
        ]
        if not top_lines:
            return None

        anchor_indices = [
            index
            for index, line in enumerate(top_lines)
            if self._IDENTITY_LINE_RE.search(normalize_text(line.text))
        ]
        if not anchor_indices:
            return None

        candidate_indices: set[int] = set()
        for index in anchor_indices:
            for probe in range(max(0, index - 2), min(len(top_lines), index + 3)):
                candidate_indices.add(probe)

        ordered_candidates = [top_lines[index] for index in sorted(candidate_indices)]

        for line in ordered_candidates:
            parsed = self._extract_name_from_colon_line(line.text)
            if parsed and self._looks_like_person_name(parsed):
                return parsed

        for line in ordered_candidates:
            line_text = line.text.strip()
            if ":" in line_text:
                continue
            if self._looks_like_person_name(line_text):
                return line_text

        return None

    def _extract_name_from_colon_line(self, line_text: str) -> str | None:
        """
        Parse name-like value from a labeled single-line pattern (`LABEL: VALUE`).

        Args:
            line_text (str): OCR line text candidate.

        Returns:
            str | None: Parsed candidate value when pattern and quality checks pass.
        """
        match = self._LABELLED_NAME_RE.match(line_text)
        if not match:
            return None

        value = re.sub(r"\s+", " ", match.group("value")).strip()
        return value or None

    def _looks_like_person_name(self, text: str) -> bool:
        """
        Check whether text likely represents a person name.

        Args:
            text (str): Candidate name text.

        Returns:
            bool: `True` if the text is a conservative person-name match.
        """
        candidate = re.sub(r"\s+", " ", text).strip()
        if not candidate:
            return False

        if re.search(r"\d", candidate):
            return False

        if re.search(r"[^A-Za-z .'\-]", candidate):
            return False

        tokens = re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)?", candidate)
        if len(tokens) < 2 or len(tokens) > 4:
            return False

        if any(normalize_text(token) in self._NON_NAME_TOKENS for token in tokens):
            return False

        letters = len(re.findall(r"[A-Za-z]", candidate))
        compact = len(re.sub(r"\s+", "", candidate))
        if compact == 0:
            return False

        return (letters / compact) >= 0.8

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

    def _extract_signature_presence(
        self,
        ocr_result: OCRDocumentResult,
        pages: list[Image.Image] | None = None,
    ) -> bool:
        """
        Detect handwritten-signature evidence conservatively from page image data.

        Args:
            ocr_result (OCRDocumentResult): OCR document result containing spans/lines.
            pages (list[Image.Image] | None): Optional page images aligned with OCR pages.

        Returns:
            bool: `True` only when non-text scribble-like evidence is found.
        """
        # Signature detection depends on the image itself; if extraction is
        # running in OCR-only mode (no images), we intentionally return False.
        if not pages or not ocr_result.pages:
            return False

        first_page = ocr_result.pages[0]
        # We also require OCR lines/spans so the detector can locate likely
        # sign-off zones and mask printed text regions before component checks.
        if not first_page.lines or not first_page.spans:
            return False

        # Current heuristic is page-local and conservative: inspect only page 1.
        first_image = pages[0]
        return self._detect_handwritten_signature(first_page, first_image)

    def _detect_handwritten_signature(
        self,
        page_result: OCRPageResult,
        page_image: Image.Image,
    ) -> bool:
        """
        Detect probable handwritten signature marks in lower-page sign-off region.

        The method is conservative by design:
        - limits search to lower page (or sign-off hinted region),
        - removes OCR-text boxes from analysis,
        - requires non-trivial connected components with scribble-like geometry.

        Args:
            page_result: OCR page result with spans and lines.
            page_image (Image.Image): Corresponding page image.

        Returns:
            bool: `True` if a handwritten-like mark is detected, else `False`.
        """
        # Convert to grayscale first so thresholding/connected-component logic operates in one dimension.
        image_array = pil_to_np(page_image)
        gray = ensure_grayscale(image_array)
        if gray.ndim != 2 or gray.size == 0:
            return False

        gray_u8 = gray.astype(np.uint8, copy=False)
        height, width = gray_u8.shape
        if (
            height < self._SIGNATURE_MIN_PAGE_SIDE
            or width < self._SIGNATURE_MIN_PAGE_SIDE
        ):
            return False

        # 1) Select a conservative lower-page search window, optionally nudged
        # by sign-off text anchors (e.g. "Kind regards").
        search_window = self._resolve_signature_search_window(page_result, height)
        if search_window is None:
            return False

        y_start, y_end = search_window
        roi = gray_u8[y_start:y_end, :]

        # 2) Build mask for OCR text boxes so typed text does not count as ink.
        text_mask = self._build_text_mask(page_result, y_start, y_end, width)
        
        # 3) Keep only non-text dark regions and denoise morphology artifacts.
        candidate = self._build_signature_candidate_mask(roi, text_mask)
        if int(np.count_nonzero(candidate)) < self._MIN_CANDIDATE_PIXELS:
            return False

        # 4) Count connected components that match signature-like geometry.
        signature_components = self._count_signature_components(candidate)
        return signature_components >= self._MIN_SIGNATURE_COMPONENTS

    def _resolve_signature_search_window(
        self,
        page_result: OCRPageResult,
        height: int,
    ) -> tuple[int, int] | None:
        """
        Choose lower-page y-range where handwritten signatures are likely to appear.

        Args:
            page_result (OCRPageResult): OCR page metadata with reconstructed lines.
            height (int): Page image height in pixels.

        Returns:
            tuple[int, int] | None: `(y_start, y_end)` inclusive-exclusive ROI bounds,
            or `None` if a meaningful region cannot be formed.
        """
        y_start = int(height * self._SIGNATURE_SEARCH_START_RATIO)
        y_end = int(height * self._SIGNATURE_SEARCH_END_RATIO)

        signoff_hints = self._collect_signoff_hint_ymins(page_result)
        if signoff_hints:
            # Start no higher than the earliest sign-off hint to avoid body text.
            y_start = max(y_start, int(min(signoff_hints)))

        y_start = max(0, min(y_start, height - 1))
        y_end = max(y_start + 1, min(y_end, height))

        min_roi_height = int(height * self._SIGNATURE_MIN_ROI_HEIGHT_RATIO)
        if (y_end - y_start) < min_roi_height:
            return None

        return y_start, y_end

    def _collect_signoff_hint_ymins(self, page_result: OCRPageResult) -> list[float]:
        """
        Collect y-min coordinates for sign-off text hints (e.g. 'Kind regards').

        Args:
            page_result (OCRPageResult): OCR page metadata with reconstructed lines.

        Returns:
            list[float]: Y-min values of detected sign-off hint lines.
        """
        hints: list[float] = []
        for line in page_result.lines:
            if not line.bbox:
                continue
            if self._SIGNOFF_HINT_RE.search(normalize_text(line.text)):
                _, y_min, _, _ = bbox_bounds(line.bbox)
                hints.append(y_min)
        return hints

    def _build_text_mask(
        self,
        page_result: OCRPageResult,
        y_start: int,
        y_end: int,
        width: int,
    ) -> np.ndarray:
        """
        Build binary mask that covers OCR text boxes inside the signature ROI.

        Args:
            page_result (OCRPageResult): OCR page metadata with text spans.
            y_start (int): ROI start y-coordinate.
            y_end (int): ROI end y-coordinate.
            width (int): Image width in pixels.

        Returns:
            np.ndarray: Binary text mask where text regions are 255.
        """
        text_mask = np.zeros((y_end - y_start, width), dtype=np.uint8)

        for span in page_result.spans:
            if span.bbox is None:
                continue

            x_min, span_y_min, x_max, span_y_max = bbox_bounds(span.bbox)
            if span_y_max < y_start or span_y_min > y_end:
                continue

            x1 = max(0, int(x_min) - self._TEXT_MASK_PAD)
            x2 = min(width, int(x_max) + self._TEXT_MASK_PAD)
            y1 = max(y_start, int(span_y_min) - self._TEXT_MASK_PAD) - y_start
            y2 = min(y_end, int(span_y_max) + self._TEXT_MASK_PAD) - y_start

            if x2 <= x1 or y2 <= y1:
                continue

            text_mask[y1:y2, x1:x2] = 255

        return text_mask

    def _build_signature_candidate_mask(
        self,
        roi: np.ndarray,
        text_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Produce cleaned non-text ink mask used for handwritten-signature detection.

        Args:
            roi (np.ndarray): Grayscale ROI from lower page.
            text_mask (np.ndarray): Mask of OCR text boxes within ROI.

        Returns:
            np.ndarray: Binary mask of candidate handwritten ink.
        """
        _, ink = cv2.threshold(
            roi,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        # Remove text footprint first, then keep only stable connected strokes.
        candidate = cv2.bitwise_and(ink, cv2.bitwise_not(text_mask))
        candidate = cv2.morphologyEx(
            candidate,
            cv2.MORPH_OPEN,
            np.ones((2, 2), dtype=np.uint8),
            iterations=1,
        )
        candidate = cv2.morphologyEx(
            candidate,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        )
        return candidate

    def _count_signature_components(self, candidate_mask: np.ndarray) -> int:
        """
        Count connected components that satisfy handwritten-signature geometry.

        Args:
            candidate_mask (np.ndarray): Binary non-text ink mask.

        Returns:
            int: Number of components considered signature-like.
        """
        label_image = (candidate_mask > 0).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            label_image,
            connectivity=8,
        )

        signature_components = 0
        for index in range(1, num_labels):
            _, _, comp_w, comp_h, area = stats[index]
            if self._is_signature_component(comp_w, comp_h, area):
                signature_components += 1

        return signature_components

    def _is_signature_component(self, width: int, height: int, area: int) -> bool:
        """
        Check whether one connected component matches signature-like constraints.

        Args:
            width (int): Component width in pixels.
            height (int): Component height in pixels.
            area (int): Component pixel area.

        Returns:
            bool: `True` for elongated, sparse stroke-like components.
        """
        if area < self._COMPONENT_AREA_MIN or area > self._COMPONENT_AREA_MAX:
            return False
        if width < self._COMPONENT_WIDTH_MIN or height < self._COMPONENT_HEIGHT_MIN:
            return False

        aspect_ratio = width / max(1, height)
        if aspect_ratio < self._COMPONENT_ASPECT_RATIO_MIN:
            return False

        density = area / max(1, width * height)
        return density <= self._COMPONENT_DENSITY_MAX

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
