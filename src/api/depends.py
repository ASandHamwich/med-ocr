"""FastAPI dependency providers for API resources."""

from fastapi import Request

from src.api.pipeline.ocr_pipeline import OCRPipeline


def get_ocr_pipeline(request: Request) -> OCRPipeline:
    """Return the OCR pipeline initialized during app startup."""
    return request.app.state.ocr_pipeline
