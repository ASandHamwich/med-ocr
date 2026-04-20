from pathlib import Path
from typing import Any
from PIL import Image
import numpy as np
from paddleocr import PaddleOCR
from src.ocr.engine.base import OCREngine
from src.ocr.result import OCRPageResult, OCRSpan
from src.utils.config import load_yaml_config
from src.utils.image_handling import pil_to_np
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
        - `ocr_kwargs` for `PaddleOCR.ocr(...)`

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
    def _normalize_bbox(raw_bbox) -> list[tuple[float, float]] | None:
        """
        Normalize a PaddleOCR polygon bounding box to float tuples.

        Args:
            raw_bbox: PaddleOCR bbox payload.

        Returns:
            list[tuple[float, float]] | None: Polygon points as `(x, y)` floats, or `None` when payload is invalid.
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
    def _ensure_predict_input_channels(array: np.ndarray) -> np.ndarray:
        """
        Ensure PaddleOCR receives an `H x W x 3` image array.

        Args:
            array (np.ndarray): Image array from preprocessing.

        Returns:
            np.ndarray: 3-channel image array for PaddleOCR.
        """
        if array.ndim == 2:
            return np.stack([array, array, array], axis=-1)

        if array.ndim == 3 and array.shape[2] == 1:
            return np.repeat(array, 3, axis=2)

        if array.ndim == 3 and array.shape[2] >= 3:
            return array[:, :, :3]

        return array

    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        """
        Run OCR on one page and convert results into the shared page schema.

        Args:
            image (Image.Image): Input page image.
            page_number (int): 1-based page index in the source document.

        Returns:
            OCRPageResult: Structured OCR output for the page.
        """
        logger.debug("Running page through PaddleOCR...")

        arr = self._ensure_predict_input_channels(pil_to_np(image))
        raw = self.ocr.predict(arr, **self.ocr_kwargs)
        logger.debug("PaddleOCR complete.")
        spans: list[OCRSpan] = []

        if raw and raw[0]:
            first_page_result = raw[0]

            if isinstance(first_page_result, dict):
                texts = first_page_result.get("rec_texts") or []
                scores = first_page_result.get("rec_scores") or []
                boxes = (
                    first_page_result.get("rec_polys")
                    or first_page_result.get("dt_polys")
                    or first_page_result.get("dt_boxes")
                    or first_page_result.get("rec_boxes")
                    or []
                )

                for index, raw_text in enumerate(texts):
                    text = str(raw_text).strip()
                    if not text:
                        continue

                    confidence_raw = scores[index] if index < len(scores) else None
                    try:
                        confidence = (
                            float(confidence_raw) if confidence_raw is not None else None
                        )
                    except (TypeError, ValueError):
                        confidence = None

                    raw_bbox = boxes[index] if index < len(boxes) else None
                    bbox = self._normalize_bbox(raw_bbox)

                    spans.append(
                        OCRSpan(
                            text=text,
                            confidence=confidence,
                            bbox=bbox,
                        )
                    )
            elif isinstance(first_page_result, (list, tuple)):
                for item in first_page_result:
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        continue

                    bbox = self._normalize_bbox(item[0])
                    rec = item[1]
                    if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                        continue

                    text = str(rec[0]).strip()
                    if not text:
                        continue

                    try:
                        confidence = float(rec[1])
                    except (TypeError, ValueError):
                        confidence = None

                    spans.append(
                        OCRSpan(
                            text=text,
                            confidence=confidence,
                            bbox=bbox,
                        )
                    )

        full_text = "\n".join(span.text for span in spans)
        avg_confidence = (
            sum(span.confidence for span in spans if span.confidence is not None) / len(spans)
            if spans else None
        )

        return OCRPageResult(
            page_number=page_number,
            full_text=full_text,
            spans=spans,
            avg_confidence=avg_confidence,
            engine_name=self.name,
            width=image.size[0],
            height=image.size[1],
        )
