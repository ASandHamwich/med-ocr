"""Factory and orchestration helpers for OCR engine execution."""

from __future__ import annotations

from typing import Any

from src.ocr.engine.base import OCREngine
from src.ocr.engine.paddleocr import PaddleOCREngine
from src.ocr.engine.tesseract import TesseractOCREngine


def build_ocr_engine(config: dict[str, Any]) -> OCREngine:
    """
    Build an OCR engine instance from configuration.

    Args:
        config (dict[str, Any]): Parsed OCR configuration mapping.

    Returns:
        OCREngine: Configured OCR engine implementation.

    Raises:
        ValueError: If the configured engine name is unsupported.
    """
    ocr_cfg = config["ocr"]
    engine_name = ocr_cfg["engine"]

    if engine_name == "paddle":
        paddle_cfg = ocr_cfg.get("paddle", {})
        return PaddleOCREngine(
            config_path=paddle_cfg.get("config_path", "config/ocr.yaml"),
        )

    if engine_name == "tesseract":
        tess_cfg = ocr_cfg.get("tesseract", {})
        return TesseractOCREngine(
            config_path=tess_cfg.get("config_path", "config/ocr.yaml"),
        )

    raise ValueError(f"Unsupported OCR engine: {engine_name}")
