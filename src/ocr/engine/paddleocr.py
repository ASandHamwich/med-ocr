"""PaddleOCR engine adapter that maps raw outputs into shared OCR schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paddleocr import PaddleOCR
from PIL import Image

from src.ocr.engine.base import OCREngine
from src.ocr.line_reconstruction import reconstruct_lines_from_spans
from src.ocr.result import OCRPageResult, OCRSpan
from src.utils.config import load_yaml_config
from src.utils.image_handling import ensure_three_channel, pil_to_np
from src.utils.logger import get_logger

DEFAULT_OCR_CONFIG_PATH = Path("config/ocr.yaml")
logger = get_logger(__name__)


def _load_paddle_config_from_yaml(config_path: str | Path) -> dict[str, Any]:
    """
    Load PaddleOCR configuration from a YAML file.

    Supported YAML shapes:
    - full app config: `ocr.paddle`
    - direct section: `paddle`
    - direct paddle config payload

    Args:
        config_path (str | Path): Path to the YAML configuration file.

    Returns:
        dict[str, Any]: PaddleOCR-specific config mapping.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config payload or `paddle` section is invalid.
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

        paddle_cfg = ocr_cfg.get("paddle", {})
    elif "paddle" in config:
        paddle_cfg = config["paddle"]
    else:
        paddle_cfg = config

    if not isinstance(paddle_cfg, dict):
        raise ValueError(f"`paddle` section must be a mapping in: {path}")

    return paddle_cfg


class PaddleOCREngine(OCREngine):
    """OCR engine implementation backed by the `paddleocr` package."""

    name = "paddle"

    def __init__(self, *, config_path: str | Path = DEFAULT_OCR_CONFIG_PATH):
        """
        Initialize the PaddleOCR engine from YAML configuration.

        Parameters are read from `ocr.paddle` in the YAML file.

        Supported keys under `ocr.paddle`:
        - `init_kwargs` for `PaddleOCR(...)`
        - `ocr_kwargs` for `PaddleOCR.predict(...)`

        Args:
            config_path (str | Path): Path to OCR YAML config.

        Raises:
            ValueError: If `init_kwargs` or `ocr_kwargs` are not mappings.
        """
        paddle_cfg = _load_paddle_config_from_yaml(config_path)

        yaml_init_kwargs = paddle_cfg.get("init_kwargs", {})
        yaml_ocr_kwargs = paddle_cfg.get("ocr_kwargs", {})

        if yaml_init_kwargs is not None and not isinstance(yaml_init_kwargs, dict):
            raise ValueError("`init_kwargs` in paddle config must be a mapping.")

        if yaml_ocr_kwargs is not None and not isinstance(yaml_ocr_kwargs, dict):
            raise ValueError("`ocr_kwargs` in paddle config must be a mapping.")

        self.init_kwargs = yaml_init_kwargs
        self.ocr_kwargs = yaml_ocr_kwargs
        self.ocr = PaddleOCR(**self.init_kwargs)

    @staticmethod
    def _normalize_bbox(raw_bbox: Any) -> list[tuple[float, float]] | None:
        """
        Normalize a PaddleOCR polygon bounding box to float tuples.

        Args:
            raw_bbox (Any): PaddleOCR bbox payload.

        Returns:
            list[tuple[float, float]] | None: Polygon points as `(x, y)` floats,
            or `None` when the payload is invalid.
        """
        if raw_bbox is None:
            return None

        # Some schemas may return flattened points [x1, y1, ..., x4, y4].
        if (
            isinstance(raw_bbox, (list, tuple))
            and len(raw_bbox) == 8
            and all(isinstance(value, (int, float)) for value in raw_bbox)
        ):
            return [
                (float(raw_bbox[index]), float(raw_bbox[index + 1]))
                for index in range(0, len(raw_bbox), 2)
            ]

        try:
            return [(float(x), float(y)) for x, y in raw_bbox]
        except Exception:
            return None

    @staticmethod
    def _safe_confidence(raw_confidence: Any) -> float | None:
        """
        Coerce Paddle confidence values into `float | None`.

        Args:
            raw_confidence (Any): Raw confidence value from Paddle output.

        Returns:
            float | None: Parsed numeric confidence or `None` when unavailable.
        """
        if raw_confidence is None:
            return None

        try:
            return float(raw_confidence)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _resolve_box_candidates(page_result: dict[str, Any]) -> list[Any]:
        """
        Resolve bbox container key from a Paddle page-result dictionary.

        Args:
            page_result (dict[str, Any]): First-page Paddle prediction mapping.

        Returns:
            list[Any]: Sequence of bbox payloads aligned with `rec_texts`.
        """
        return (
            page_result.get("rec_polys")
            or page_result.get("dt_polys")
            or page_result.get("dt_boxes")
            or page_result.get("rec_boxes")
            or []
        )

    @classmethod
    def _extract_spans_from_page_result(cls, page_result: dict[str, Any]) -> list[OCRSpan]:
        """
        Convert one Paddle page-result dictionary into normalized OCR spans.

        Args:
            page_result (dict[str, Any]): Paddle page payload containing
                `rec_texts`, optional `rec_scores`, and polygon box keys.

        Returns:
            list[OCRSpan]: Normalized spans in Paddle output order.
        """
        texts = page_result.get("rec_texts") or []
        scores = page_result.get("rec_scores") or []
        boxes = cls._resolve_box_candidates(page_result)

        spans: list[OCRSpan] = []
        for index, raw_text in enumerate(texts):
            text = str(raw_text).strip()
            if not text:
                continue

            confidence_raw = scores[index] if index < len(scores) else None
            confidence = cls._safe_confidence(confidence_raw)
            raw_bbox = boxes[index] if index < len(boxes) else None

            spans.append(
                OCRSpan(
                    text=text,
                    confidence=confidence,
                    bbox=cls._normalize_bbox(raw_bbox),
                )
            )

        return spans

    @classmethod
    def _extract_spans_from_prediction(cls, prediction: Any) -> list[OCRSpan]:
        """
        Extract spans from the raw `PaddleOCR.predict(...)` return value.

        Args:
            prediction (Any): Raw prediction object from PaddleOCR.

        Returns:
            list[OCRSpan]: Extracted spans, or an empty list when payload is empty
            or has an unsupported shape.
        """
        if not isinstance(prediction, (list, tuple)) or not prediction:
            return []

        first_page_result = prediction[0]
        if not isinstance(first_page_result, dict):
            logger.debug(
                "PaddleOCR prediction ignored due to unsupported schema type=%s",
                type(first_page_result).__name__,
            )
            return []

        return cls._extract_spans_from_page_result(first_page_result)

    @staticmethod
    def _compute_avg_confidence(spans: list[OCRSpan]) -> float | None:
        """
        Compute mean confidence over spans with numeric confidence values.

        Args:
            spans (list[OCRSpan]): Extracted OCR spans.

        Returns:
            float | None: Mean confidence, or `None` when no confidences exist.
        """
        confidences = [span.confidence for span in spans if span.confidence is not None]
        if not confidences:
            return None
        return sum(confidences) / len(confidences)

    def _build_page_result(
        self,
        image: Image.Image,
        page_number: int,
        spans: list[OCRSpan],
    ) -> OCRPageResult:
        """
        Build the shared OCR page-result model from extracted spans.

        Args:
            image (Image.Image): Original page image.
            page_number (int): 1-based page index.
            spans (list[OCRSpan]): Extracted spans for this page.

        Returns:
            OCRPageResult: Normalized page result including reconstructed lines.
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
            page_number (int): 1-based page index in the source document.

        Returns:
            OCRPageResult: Structured OCR output for the page.
        """
        logger.info("Running page through PaddleOCR...")

        # Paddle inference expects color-style input. Keep this adapter as the
        # final source of truth so preprocessing can stay engine-agnostic.
        image_array = ensure_three_channel(pil_to_np(image))
        prediction = self.ocr.predict(image_array, **self.ocr_kwargs)
        logger.info("PaddleOCR complete.")

        spans = self._extract_spans_from_prediction(prediction)
        page_result = self._build_page_result(image, page_number, spans)

        logger.debug(
            "PaddleOCR page summary | page=%s | spans=%s | lines=%s | avg_confidence=%s | text_preview=%r",
            page_number,
            len(page_result.spans),
            len(page_result.lines),
            page_result.avg_confidence,
            page_result.full_text[:200],
        )
        return page_result
