from pathlib import Path
from typing import Any

from PIL import Image
import pytesseract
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
            x (int): x value.
            y (int): y value.
            w (int): width.
            h (int): height.

        Returns:
            list[tuple[float, float]]: List of axes aligned coordinates.
        """
        return [
            (float(x), float(y)),
            (float(x + w), float(y)),
            (float(x + w), float(y + h)),
            (float(x), float(y + h)),
        ]

    def _construct_args(self) -> list[str]:
        """
        Helper function to put together arguments for OCR call.

        Args:
            None

        Returns:
            list[str]: All arguments contained in a list.
        """
        config_parts = [f"--psm {self.psm}"]

        if self.oem is not None:
            config_parts.append(f"--oem {int(self.oem)}")

        if self.extra_config:
            config_parts.append(self.extra_config)

        config = " ".join(config_parts)

        return config

    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        """
        Run OCR on one page and convert results into the shared page schema.

        Args:
            image (Image.Image): Image to conduct OCR on.
            page_number (int): Current page number.

        Returns:
            OCRPageResult: Standardised result from OCR.
        """
        logger.info("Running page through Tesseract OCR...")
        config = self._construct_args()

        call_kwargs = {
            **self.image_to_data_kwargs,
            "lang": self.lang,
            "config": config,
            "output_type": Output.DICT,
        }

        data = pytesseract.image_to_data(pil_to_np(image), **call_kwargs)
        logger.info("Tesseract OCR complete.")

        spans: list[OCRSpan] = []

        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            conf_raw = data["conf"][i]

            if not text:
                continue

            try:
                confidence = float(conf_raw)
                
            except (TypeError, ValueError):
                confidence = None

            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])

            spans.append(
                OCRSpan(
                    text=text,
                    confidence=confidence
                    if confidence is None or confidence >= 0
                    else None,
                    bbox=self._bbox_from_xywh(x, y, w, h),
                )
            )

        full_text = "\n".join(span.text for span in spans)
        confidences = [s.confidence for s in spans if s.confidence is not None]
        avg_confidence = sum(confidences) / len(confidences) if confidences else None

        logger.debug(f"OCR Full Text: {full_text}")
        logger.debug(f"Average Confidence: {avg_confidence}")
        logger.debug(f"Spans: {str(spans)}")

        page_result = OCRPageResult(
            page_number=page_number,
            full_text=full_text,
            spans=spans,
            lines=reconstruct_lines_from_spans(spans, page_number=page_number),
            avg_confidence=avg_confidence,
            engine_name=self.name,
            width=image.size[0],
            height=image.size[1],
        )
        logger.debug(f"Lines: {str(page_result.lines)}")
        return page_result
