"""API route handlers for OCR document processing."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Form, UploadFile
from fastapi.responses import JSONResponse

from src.api.depends import (
    EvaluationSettings,
    get_evaluation_settings,
    get_pipeline_dispatcher,
)
from src.api.pipeline.dispatcher import PipelineDispatcher, PipelineName
from src.evaluation import create_document, evaluate_run, get_connection
from src.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


def _optional_nonempty(value: str | None) -> str | None:
    """
    Normalize optional text form fields.

    Args:
        value (str | None): Raw form field value.

    Returns:
        str | None: Stripped value, or `None` when input is empty.
    """
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


def _parse_ground_truth_json(
    raw_payload: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Parse optional ground-truth JSON payload supplied through multipart form data.

    Supported payload shapes:
    1. Flat fields object:
       {"claimant_name": "JOHN DOE", "total_amount": "49.28"}
    2. Wrapped object:
       {"document_type": "receipt", "fields": {...}}

    Args:
        raw_payload (str | None): Raw form value for ground truth JSON.

    Returns:
        tuple[dict[str, Any] | None, str | None]:
            - Parsed field payload (or `None` if omitted).
            - Optional ground-truth document type extracted from wrapped payload.

    Raises:
        ValueError: If payload is invalid JSON or not an object.
    """
    if raw_payload is None or not raw_payload.strip():
        return None, None

    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        raise ValueError("ground_truth_json must be valid JSON.") from exc

    if not isinstance(payload, dict):
        raise ValueError("ground_truth_json must be a JSON object.")

    if "fields" in payload:
        fields = payload.get("fields")
        document_type = payload.get("document_type")

        if not isinstance(fields, dict):
            raise ValueError("ground_truth_json.fields must be a JSON object.")
        if document_type is not None and not isinstance(document_type, str):
            raise ValueError("ground_truth_json.document_type must be a string.")

        normalized_document_type = (
            document_type.strip() if isinstance(document_type, str) else None
        )
        return fields, (normalized_document_type or None)

    return payload, None


def _persist_request_evaluation(
    *,
    trace_id: str,
    settings: EvaluationSettings,
    filename: str | None,
    content_type: str | None,
    selected_pipeline: PipelineName,
    document_type: str,
    final_json: dict[str, Any],
    total_time: float,
    stage_timings: dict[str, float],
    ground_truth_document_type: str | None,
    ground_truth_json: dict[str, Any] | None,
    notes: str | None,
) -> int | None:
    """
    Persist one API request into evaluation storage.

    Tracking failures are intentionally isolated from request processing to avoid
    turning observability issues into user-facing OCR failures.

    Args:
        trace_id (str): Request correlation id.
        settings (EvaluationSettings): Runtime evaluation persistence settings.
        filename (str | None): Uploaded filename.
        content_type (str | None): Uploaded MIME type.
        selected_pipeline (PipelineName): Pipeline selected for this request.
        document_type (str): Predicted document type from the pipeline.
        final_json (dict[str, Any]): Normalized output payload.
        total_time (float): End-to-end processing time in seconds.
        stage_timings (dict[str, float]): Per-stage timing data.
        ground_truth_document_type (str | None): Optional gold label.
        ground_truth_json (dict[str, Any] | None): Optional gold extraction payload.
        notes (str | None): Optional evaluator notes.

    Returns:
        int | None: Created evaluation run id, or `None` if evaluation is disabled.

    Raises:
        sqlite3.Error: If database operations fail.
        ValueError: If evaluation payload validation fails.
    """
    if not settings.enabled:
        return None

    evaluation_connection = get_connection(settings.db_path, initialize=True)
    try:
        document_id = create_document(
            evaluation_connection,
            filename=filename or "uploaded_document",
            ground_truth_document_type=ground_truth_document_type,
            ground_truth_json=ground_truth_json,
            notes=notes,
        )
        evaluation_result = evaluate_run(
            document_id=document_id,
            predicted_document_type=document_type,
            predicted_json=final_json,
            ground_truth_json=ground_truth_json,
            raw_response={
                "trace_id": trace_id,
                "content_type": content_type,
                "stage_timings": stage_timings,
                "total_time_seconds": total_time,
            },
            pipeline_name=selected_pipeline,
            latency_ms=total_time * 1000,
            connection=evaluation_connection,
        )
        return int(evaluation_result["run_id"])
    finally:
        evaluation_connection.close()


@router.post("/ocr")
async def ocr_endpoint(
    file: UploadFile,
    pipeline: PipelineName | None = None,
    ground_truth_document_type: str | None = Form(default=None),
    ground_truth_json: str | None = Form(default=None),
    evaluation_notes: str | None = Form(default=None),
    dispatcher: PipelineDispatcher = Depends(get_pipeline_dispatcher),
    evaluation_settings: EvaluationSettings = Depends(get_evaluation_settings),
) -> JSONResponse:
    """
    Process an uploaded document through either OCR or LLM pipeline.

    Args:
        file (UploadFile): Uploaded document file (PDF or image).
        pipeline (PipelineName | None): Optional pipeline selector (`ocr` or `llm`).
        ground_truth_document_type (str | None): Optional gold document type label.
        ground_truth_json (str | None): Optional gold JSON payload (multipart form value).
            Supports:
            - flat fields object
            - wrapped object with `document_type` + `fields`
        evaluation_notes (str | None): Optional notes persisted with evaluation document row.
        dispatcher (PipelineDispatcher): Startup-initialized pipeline dispatcher.
        evaluation_settings (EvaluationSettings): Startup-initialized evaluation persistence settings.

    Returns:
        JSONResponse: Structured success payload with document type, elapsed time, and final JSON.

    Notes:
        - Evaluation persistence failures are logged but do not fail the request.
        - Invalid `ground_truth_json` is treated as a request error and returned
          as a 400 response payload.
    """
    trace_id = uuid4().hex[:8]
    try:
        parsed_ground_truth_json, inferred_document_type = _parse_ground_truth_json(
            ground_truth_json
        )
        explicit_document_type = _optional_nonempty(ground_truth_document_type)
        # Explicit form field wins over wrapped JSON document_type when both exist.
        effective_ground_truth_document_type = (
            explicit_document_type or inferred_document_type
        )
        if (
            explicit_document_type
            and inferred_document_type
            and explicit_document_type != inferred_document_type
        ):
            logger.warning(
                "Ground-truth document type mismatch; using explicit form value | trace_id=%s | form_value=%s | json_value=%s",
                trace_id,
                explicit_document_type,
                inferred_document_type,
            )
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

        evaluation_run_id: int | None = None
        try:
            # Evaluation persistence is best-effort by design. Request success
            # should not depend on SQLite availability.
            evaluation_run_id = _persist_request_evaluation(
                trace_id=trace_id,
                settings=evaluation_settings,
                filename=file.filename,
                content_type=file.content_type,
                selected_pipeline=selected_pipeline,
                document_type=document_type,
                final_json=final_json,
                total_time=total_time,
                stage_timings=stage_timings,
                ground_truth_document_type=effective_ground_truth_document_type,
                ground_truth_json=parsed_ground_truth_json,
                notes=_optional_nonempty(evaluation_notes),
            )
            if evaluation_run_id is not None:
                logger.info(
                    "Document request evaluation persisted | trace_id=%s | evaluation_run_id=%s",
                    trace_id,
                    evaluation_run_id,
                )
        except Exception:
            logger.exception(
                "Document request evaluation persistence failed | trace_id=%s",
                trace_id,
            )

        return JSONResponse(
            {
                "message": "Processing completed.",
                "result": {
                    "document_type": document_type,
                    "total_time": round(total_time, 2),
                    "evaluation_run_id": evaluation_run_id,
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
