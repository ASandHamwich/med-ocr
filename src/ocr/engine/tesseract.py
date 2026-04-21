"""Tesseract engine adapter that maps OCR output into shared page schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image
from pytesseract import Output

from src.ocr.engine.base import OCREngine
from src.ocr.line_reconstruction import reconstruct_lines_from_spans
from src.ocr.result import OCRPageResult, OCRSpan
from src.utils.config import load_yaml_config
from src.utils.image_handling import pil_to_np
from src.utils.logger import get_logger

DEFAULT_OCR_CONFIG_PATH = Path("config/ocr.yaml")
logger = get_logger(__name__)


def _load_tesseract_config_from_yaml(config_path: str | Path) -> dict[str, Any]:
    """
    Load Tesseract configuration from a YAML file.

    Supported YAML shapes:
    - full app config: `ocr.tesseract`
    - direct section: `tesseract`
    - direct tesseract config payload

    Args:
        config_path (str | Path): Path to OCR config YAML.

    Returns:
        dict[str, Any]: Tesseract-specific configuration mapping.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If config payload is not a valid mapping.
    """
    path = Path(config_path)
    try:
        config = load_yaml_config(path)

    except FileNotFoundError as exc:
        raise FileNotFoundError(f"OCR config not found: {path}") from exc

    except ValueError as exc:
        raise ValueError(
            f"OCR config must be a non-empty YAML mapping: {path}"
        ) from exc

    if "ocr" in config:
        ocr_cfg = config["ocr"]

        if not isinstance(ocr_cfg, dict):
            raise ValueError(f"`ocr` section must be a mapping in: {path}")

        tesseract_cfg = ocr_cfg.get("tesseract", {})

    elif "tesseract" in config:
        tesseract_cfg = config["tesseract"]

    else:
        tesseract_cfg = config

    if not isinstance(tesseract_cfg, dict):
        raise ValueError(f"`tesseract` section must be a mapping in: {path}")

    return tesseract_cfg


class TesseractOCREngine(OCREngine):
    """OCR engine implementation backed by the `pytesseract` package."""

    name = "tesseract"

    def __init__(self, *, config_path: str | Path = DEFAULT_OCR_CONFIG_PATH):
        """
        Initialize the Tesseract OCR engine from YAML configuration.

        Args:
            config_path (str | Path): Path to OCR YAML config.

        Raises:
            ValueError: If `image_to_data_kwargs` is not a mapping.
        """
        tesseract_cfg = _load_tesseract_config_from_yaml(config_path)
        image_to_data_kwargs = tesseract_cfg.get("image_to_data_kwargs") or {}

        if not isinstance(image_to_data_kwargs, dict):
            raise ValueError(
                "`image_to_data_kwargs` in tesseract config must be a mapping."
            )

        self.lang = str(tesseract_cfg.get("lang", "eng"))
        self.psm = int(tesseract_cfg.get("psm", 6))
        self.oem = tesseract_cfg.get("oem")
        self.extra_config = str(tesseract_cfg.get("config", "")).strip()
        self.image_to_data_kwargs = image_to_data_kwargs

    @staticmethod
    def _bbox_from_xywh(x: int, y: int, w: int, h: int) -> list[tuple[float, float]]:
        """
        Convert an axis-aligned box (`x,y,w,h`) to a 4-point polygon.

        Args:
            x (int): Left coordinate.
            y (int): Top coordinate.
            w (int): Box width.
            h (int): Box height.

        Returns:
            list[tuple[float, float]]: Polygon in clockwise order.
        """
        return [
            (float(x), float(y)),
            (float(x + w), float(y)),
            (float(x + w), float(y + h)),
            (float(x), float(y + h)),
        ]

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        """
        Parse a float from mixed OCR payload values.

        Args:
            value (Any): Raw numeric value from Tesseract output.

        Returns:
            float | None: Parsed float, or `None` when parsing fails.
        """
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_int(value: Any) -> int:
        """
        Parse an integer from mixed OCR payload values.

        Args:
            value (Any): Raw numeric value from Tesseract output.

        Returns:
            int: Parsed integer.

        Raises:
            ValueError: If value cannot be parsed as int.
            TypeError: If value has incompatible type.
        """
        return int(value)

    @staticmethod
    def _compute_avg_confidence(spans: list[OCRSpan]) -> float | None:
        """
        Compute mean confidence across spans that have numeric confidence.

        Args:
            spans (list[OCRSpan]): Extracted OCR spans.

        Returns:
            float | None: Mean confidence, or `None` when unavailable.
        """
        confidences = [span.confidence for span in spans if span.confidence is not None]
        if not confidences:
            return None
        return sum(confidences) / len(confidences)

    def _construct_args(self) -> str:
        """
        Build config string passed into `pytesseract.image_to_data`.

        Returns:
            str: Whitespace-joined Tesseract config flags.
        """
        config_parts = [f"--psm {self.psm}"]

        if self.oem is not None:
            config_parts.append(f"--oem {int(self.oem)}")

        if self.extra_config:
            config_parts.append(self.extra_config)

        return " ".join(config_parts)

    def _build_call_kwargs(self) -> dict[str, Any]:
        """
        Build keyword arguments for `pytesseract.image_to_data`.

        Returns:
            dict[str, Any]: Final call kwargs.

        Notes:
            Reserved keys (`lang`, `config`, `output_type`) are always enforced
            from engine config, even if YAML `image_to_data_kwargs` provides them.
        """
        config = self._construct_args()
        return {
            **self.image_to_data_kwargs,
            "lang": self.lang,
            "config": config,
            "output_type": Output.DICT,
        }

    def _run_tesseract(self, image: Image.Image) -> dict[str, list[Any]]:
        """
        Execute `pytesseract.image_to_data` for one page image.

        Args:
            image (Image.Image): Input page image.

        Returns:
            dict[str, list[Any]]: Raw Tesseract dictionary output.
        """
        call_kwargs = self._build_call_kwargs()
        # pytesseract works on numpy arrays; conversion is centralized here.
        return pytesseract.image_to_data(pil_to_np(image), **call_kwargs)

    def _extract_spans_from_data(self, data: dict[str, list[Any]]) -> list[OCRSpan]:
        """
        Convert Tesseract dictionary output to normalized OCR spans.

        Args:
            data (dict[str, list[Any]]): Raw output from `image_to_data`.

        Returns:
            list[OCRSpan]: Extracted spans in Tesseract output order.
        """
        spans: list[OCRSpan] = []

        text_values = data.get("text") or []
        conf_values = data.get("conf") or []
        left_values = data.get("left") or []
        top_values = data.get("top") or []
        width_values = data.get("width") or []
        height_values = data.get("height") or []

        row_count = len(text_values)

        for index in range(row_count):
            text = str(text_values[index]).strip()
            if not text:
                continue

            raw_confidence = conf_values[index] if index < len(conf_values) else None
            confidence = self._safe_float(raw_confidence)
            if confidence is not None and confidence < 0:
                confidence = None

            x = self._safe_int(left_values[index])
            y = self._safe_int(top_values[index])
            width = self._safe_int(width_values[index])
            height = self._safe_int(height_values[index])

            spans.append(
                OCRSpan(
                    text=text,
                    confidence=confidence,
                    bbox=self._bbox_from_xywh(x, y, width, height),
                )
            )

        return spans

    def _build_page_result(
        self,
        image: Image.Image,
        page_number: int,
        spans: list[OCRSpan],
    ) -> OCRPageResult:
        """
        Build shared OCR page result from extracted Tesseract spans.

        Args:
            image (Image.Image): Original input page image.
            page_number (int): 1-based page index.
            spans (list[OCRSpan]): Extracted OCR spans.

        Returns:
            OCRPageResult: Normalized page result with reconstructed lines.
        """
        full_text = "\n".join(span.text for span in spans)
        avg_confidence = self._compute_avg_confidence(spans)

        return OCRPageResult(
            page_number=page_number,
            full_text=full_text,
            spans=spans,
            lines=reconstruct_lines_from_spans(spans, page_number=page_number),
            avg_confidence=avg_confidence,
            engine_name=self.name,
            width=image.size[0],
            height=image.size[1],
        )

    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        """
        Run OCR on one page and convert results into the shared page schema.

        Args:
            image (Image.Image): Input page image.
            page_number (int): 1-based page index.

        Returns:
            OCRPageResult: Structured OCR output for the page.
        """
        logger.info("Running page through Tesseract OCR...")
        data = self._run_tesseract(image)
        logger.info("Tesseract OCR complete.")

        spans = self._extract_spans_from_data(data)
        page_result = self._build_page_result(image, page_number, spans)

        logger.debug(
            "Tesseract page summary | page=%s | spans=%s | lines=%s | avg_confidence=%s | text_preview=%r",
            page_number,
            len(page_result.spans),
            len(page_result.lines),
            page_result.avg_confidence,
            page_result.full_text[:200],
        )
        return page_result
