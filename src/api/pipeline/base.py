"""Shared API pipeline protocol definitions."""

from __future__ import annotations

from typing import Any, Protocol

StageTimings = dict[str, float]


class DocumentPipeline(Protocol):
    """
    Shared contract for document-processing pipelines.

    Implementations should load an uploaded document and return:
    - predicted document type
    - normalized JSON payload
    - total runtime in seconds
    """

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        *,
        trace_id: str | None = None,
    ) -> tuple[str, dict[str, Any], float, StageTimings]:
        """Run a pipeline on uploaded document bytes."""
        ...
