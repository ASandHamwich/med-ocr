"""Tests for standardized API error-response contract."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.depends import (
    EvaluationSettings,
    get_evaluation_settings,
    get_pipeline_dispatcher,
)
from src.api.routes import router


class _StubDispatcher:
    """Small dispatcher stub for endpoint error-path tests."""

    default_pipeline = "ocr"

    def __init__(
        self,
        result: tuple[str, dict[str, Any], float, dict[str, float]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error

    def run_uploaded_document(
        self,
        pipeline_name: str,
        *,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        trace_id: str | None = None,
    ) -> tuple[str, dict[str, Any], float, dict[str, float]]:
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _build_client(dispatcher: _StubDispatcher) -> TestClient:
    """Create a route-only app with dependency overrides for endpoint tests."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_pipeline_dispatcher] = lambda: dispatcher
    app.dependency_overrides[get_evaluation_settings] = (
        lambda: EvaluationSettings(enabled=False, db_path=":memory:")
    )
    return TestClient(app)


def test_missing_file_returns_400_file_missing() -> None:
    client = _build_client(
        _StubDispatcher(result=("receipt", {}, 0.01, {"document_loading": 0.01}))
    )

    response = client.post("/ocr")

    assert response.status_code == 400
    assert response.json() == {"error": "file_missing"}


def test_invalid_mime_type_returns_400_file_missing() -> None:
    client = _build_client(
        _StubDispatcher(result=("receipt", {}, 0.01, {"document_loading": 0.01}))
    )

    response = client.post(
        "/ocr",
        files={"file": ("sample.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json() == {"error": "file_missing"}


def test_unsupported_document_from_pipeline_returns_422() -> None:
    client = _build_client(
        _StubDispatcher(
            result=("unsupported", {}, 0.02, {"document_loading": 0.01}),
        )
    )

    response = client.post(
        "/ocr",
        files={"file": ("sample.pdf", b"%PDF-1.4", "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json() == {"error": "unsupported_document_type"}


def test_ocr_unsupported_exception_returns_422() -> None:
    client = _build_client(
        _StubDispatcher(
            error=ValueError(
                "Unsupported document type: no class met min_score_threshold=5."
            )
        )
    )

    response = client.post(
        "/ocr",
        files={"file": ("sample.pdf", b"%PDF-1.4", "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json() == {"error": "unsupported_document_type"}


def test_internal_failure_returns_500_internal_server_error() -> None:
    client = _build_client(_StubDispatcher(error=RuntimeError("boom")))

    response = client.post(
        "/ocr",
        files={"file": ("sample.pdf", b"%PDF-1.4", "application/pdf")},
    )

    assert response.status_code == 500
    assert response.json() == {"error": "internal_server_error"}
