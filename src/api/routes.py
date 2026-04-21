"""API route handlers for OCR document processing."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, UploadFile
from fastapi.responses import JSONResponse

from src.api.depends import get_pipeline_dispatcher
from src.api.pipeline.dispatcher import PipelineDispatcher, PipelineName
from src.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post("/ocr")
async def ocr_endpoint(
    file: UploadFile,
    pipeline: PipelineName | None = None,
    dispatcher: PipelineDispatcher = Depends(get_pipeline_dispatcher),
) -> JSONResponse:
    """
    Process an uploaded document through either OCR or LLM pipeline.

    Args:
        file (UploadFile): Uploaded document file (PDF or image).
        pipeline (PipelineName | None): Optional pipeline selector (`ocr` or `llm`).
        dispatcher (PipelineDispatcher): Startup-initialized pipeline dispatcher.

    Returns:
        JSONResponse: Structured success payload with document type, elapsed time, and final JSON.
    """
    trace_id = uuid4().hex[:8]
    try:
        file_bytes = await file.read()
        selected_pipeline = pipeline or dispatcher.default_pipeline
        logger.info(
            "Document request started | trace_id=%s | pipeline=%s | filename=%s | content_type=%s | bytes=%s",
            trace_id,
            selected_pipeline,
            file.filename,
            file.content_type,
            len(file_bytes),
        )
        document_type, final_json, total_time, stage_timings = (
            dispatcher.run_uploaded_document(
                selected_pipeline,
                file_bytes=file_bytes,
                filename=file.filename,
                content_type=file.content_type,
                trace_id=trace_id,
            )
        )

        logger.info(
            "Document request completed | trace_id=%s | pipeline=%s | filename=%s | "
            "document_type=%s | total_time=%.2fs | stage_timings=%s | result=%s",
            trace_id,
            selected_pipeline,
            file.filename,
            document_type,
            total_time,
            {key: round(value, 4) for key, value in stage_timings.items()},
            final_json,
        )

        return JSONResponse(
            {
                "message": "Processing completed.",
                "result": {
                    "document_type": document_type,
                    "total_time": round(total_time, 2),
                    "stage_timings": {
                        key: round(value, 4) for key, value in stage_timings.items()
                    },
                    "finalJson": final_json,
                },
            }
        )

    except Exception as exc:
        logger.exception("Document request failed | trace_id=%s", trace_id)
        return JSONResponse(
            status_code=400,
            content={"message": f"Error: {str(exc)}"},
        )
