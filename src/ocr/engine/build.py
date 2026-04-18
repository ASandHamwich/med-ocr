from src.ocr.engine.base import OCREngine
from src.ocr.engine.paddleocr import PaddleOCREngine
from src.ocr.engine.tesseract import TesseractOCREngine
from src.ocr.result import OCRPageResult
from PIL import Image


def build_ocr_engine(config: dict) -> OCREngine:
    """
    Build an OCR engine instance from configuration.

    Args:
        config (dict): Parsed OCR configuration mapping.

    Returns:
        OCREngine: Configured OCR engine implementation.

    Raises:
        ValueError: If the configured engine name is unsupported.
    """
    engine_name = config["ocr"]["engine"]

    if engine_name == "paddle":
        paddle_cfg = config["ocr"].get("paddle", {})
        return PaddleOCREngine(
            config_path=paddle_cfg.get("config_path", "config/ocr.yaml"),
        )

    elif engine_name == "tesseract":
        tess_cfg = config["ocr"].get("tesseract", {})
        return TesseractOCREngine(
            config_path=tess_cfg.get("config_path", "config/ocr.yaml"),
        )

    else:
        raise ValueError(f"Unsupported OCR engine: {engine_name}")


class OCRManager:
    """Run OCR with a primary engine and optional fallback engines."""

    def __init__(self, primary: OCREngine, fallbacks: list[OCREngine], min_confidence: float = 0.65):
        """
        Initialize the OCR manager.

        Args:
            primary (OCREngine): First OCR engine to try.
            fallbacks (list[OCREngine]): Engines used when retry conditions are met.
            min_confidence (float): Minimum average confidence to accept a result.
        """
        self.primary = primary
        self.fallbacks = fallbacks
        self.min_confidence = min_confidence

    @staticmethod
    def should_retry(result: OCRPageResult, min_confidence: float) -> bool:
        """
        Decide whether OCR should retry with another engine.

        Retries are triggered when text is empty, confidence is too low, or extracted text is too short.

        Args:
            result (OCRPageResult): OCR output from the current engine.
            min_confidence (float): Minimum average confidence threshold.

        Returns:
            bool: `True` if another engine should be attempted, else `False`.
        """
        if not result.full_text.strip():
            return True
        if result.avg_confidence is not None and result.avg_confidence < min_confidence:
            return True
        if len(result.full_text.strip()) < 20:
            return True
        return False

    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        """
        Run OCR on a page using primary engine then fallbacks as needed.

        Args:
            image (Image.Image): Input page image.
            page_number (int): 1-based page index.

        Returns:
            OCRPageResult: First acceptable OCR result, or the last attempted one.
        """
        engines = [self.primary, *self.fallbacks]
        last_result = None

        for engine in engines:
            result = engine.run_page(image, page_number=page_number)
            last_result = result

            if not self.should_retry(result, self.min_confidence):
                return result

        return last_result
