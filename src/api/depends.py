from typing import Any

from fastapi import Request

from src.classification.document_classifier import DocumentClassifier
from src.ocr.engine.base import OCREngine


def get_ocr_engine(request: Request) -> OCREngine:
    """Return the OCR engine initialized during app startup."""
    return request.app.state.ocr_engine


def get_classifier(request: Request) -> DocumentClassifier:
    """Return the document classifier initialized during app startup."""
    return request.app.state.classifier


def get_preprocessing_config(request: Request) -> dict[str, Any]:
    """Return preprocessing config loaded during app startup."""
    return request.app.state.preprocessing_config
