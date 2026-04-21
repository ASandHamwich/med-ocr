"""Standardized API error-response helpers and mapping logic."""

from __future__ import annotations

from typing import Literal

from fastapi.responses import JSONResponse

from src.utils.document_loading import DocumentLoadError

ErrorCode = Literal[
    "file_missing",
    "unsupported_document_type",
    "internal_server_error",
]


def error_response(status_code: int, error_code: ErrorCode) -> JSONResponse:
    """
    Build API-compliant error response payload.

    The API contract intentionally keeps error bodies minimal and stable:
    exactly one key (`error`) with a string code.
    """
    return JSONResponse(status_code=status_code, content={"error": error_code})


def map_exception_to_error(exc: Exception) -> tuple[int, ErrorCode]:
    """
    Map internal exceptions to the allowed public error/status contract.

    Returns:
        tuple[int, ErrorCode]: HTTP status and public error code.
    """
    if isinstance(exc, DocumentLoadError) and str(exc) == "unsupported_file_type":
        return 400, "file_missing"

    # OCR pipeline raises ValueError when no supported class meets threshold.
    if isinstance(exc, ValueError) and "Unsupported document type" in str(exc):
        return 422, "unsupported_document_type"

    # All other failures are intentionally collapsed to one public 500 code.
    return 500, "internal_server_error"
