"""API route handlers for OCR document processing."""

from typing import Any

from fastapi import APIRouter, Depends, UploadFile
from fastapi.responses import JSONResponse

from src.api.depends import (
    get_classifier,
    get_ocr_engine,
    get_preprocessing_config,
)
from src.api.pipeline.ocr_pipeline import OCRPipeline
from src.classification.document_classifier import DocumentClassifier
from src.ocr.engine.base import OCREngine
from src.preprocessing.image_checking import page_quality_metrics
from src.preprocessing.pipeline import build_preprocessor_from_config
from src.utils.document_loading import load_document

router = APIRouter()


@router.post("/ocr")
async def ocr_endpoint(
    file: UploadFile,
    ocr_engine: OCREngine = Depends(get_ocr_engine),
    classifier: DocumentClassifier = Depends(get_classifier),
    preprocessing_config: dict[str, Any] = Depends(get_preprocessing_config),
):
    """
    Process an uploaded document through preprocessing, OCR, classification, and extraction.

    Args:
        file (UploadFile): Uploaded document file (PDF or image).
        ocr_engine (OCREngine): OCR engine dependency initialized at startup.
        classifier (DocumentClassifier): Document classifier dependency initialized at startup.
        preprocessing_config (dict[str, Any]): Preprocessing config loaded from YAML.

    Returns:
        JSONResponse: Structured success payload with document type, elapsed time, and final JSON.
    """
    try:
        file_bytes = await file.read()

        # Load pages
        pages = load_document(file_bytes, file.filename, file.content_type)
        if not pages:
            raise ValueError("No pages were loaded from the uploaded document.")

        # Build request-scoped preprocessor using current page quality.
        metrics = page_quality_metrics(pages[0])
        preprocessor = build_preprocessor_from_config(preprocessing_config, metrics)
        pipeline = OCRPipeline(
            ocr_engine=ocr_engine,
            classifier=classifier,
            preprocessor=preprocessor,
        )

        # Run pipeline
        document_type, final_json, total_time = pipeline.run(pages)

        return JSONResponse({
            "message": "Processing completed.",
            "result": {
                "document_type": document_type,
                "total_time": round(total_time, 2),
                "finalJson": final_json,
            }
        })

    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"message": f"Error: {str(e)}"}
        )
