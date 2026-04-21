"""API route handlers for OCR document processing."""

from fastapi import APIRouter, Depends, UploadFile
from fastapi.responses import JSONResponse

from src.api.depends import get_ocr_pipeline
from src.api.pipeline.ocr_pipeline import OCRPipeline
from src.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post("/ocr")
async def ocr_endpoint(
    file: UploadFile,
    pipeline: OCRPipeline = Depends(get_ocr_pipeline),
):
    """
    Process an uploaded document through the OCR pipeline.

    Args:
        file (UploadFile): Uploaded document file (PDF or image).
        pipeline (OCRPipeline): Startup-initialized OCR pipeline dependency.

    Returns:
        JSONResponse: Structured success payload with document type, elapsed time, and final JSON.
    """
    try:
        file_bytes = await file.read()
        document_type, final_json, total_time = pipeline.run_uploaded_document(
            file_bytes=file_bytes,
            filename=file.filename,
            content_type=file.content_type,
        )

        logger.info(
            "OCR request completed | filename=%s | document_type=%s | total_time=%.2fs | finalJson=%s",
            file.filename,
            document_type,
            total_time,
            final_json,
        )

        return JSONResponse(
            {
                "message": "Processing completed.",
                "result": {
                    "document_type": document_type,
                    "total_time": round(total_time, 2),
                    "finalJson": final_json,
                },
            }
        )

    except Exception as exc:
        logger.exception("OCR request failed")
        return JSONResponse(
            status_code=400,
            content={"message": f"Error: {str(exc)}"},
        )
