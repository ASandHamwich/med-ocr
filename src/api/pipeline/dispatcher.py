"""Pipeline dispatcher for selecting OCR or LLM processing paths."""

from __future__ import annotations

from typing import Any, Literal

from src.api.pipeline.base import DocumentPipeline, StageTimings
from src.utils.logger import get_logger

PipelineName = Literal["ocr", "llm"]

logger = get_logger(__name__)


class PipelineDispatcher:
    """Select and run a named document-processing pipeline."""

    def __init__(
        self,
        *,
        ocr_pipeline: DocumentPipeline,
        llm_pipeline: DocumentPipeline,
        default_pipeline: PipelineName = "ocr",
    ) -> None:
        """
        Initialize dispatcher with both processing paths.

        Args:
            ocr_pipeline (DocumentPipeline): Traditional OCR pipeline instance.
            llm_pipeline (DocumentPipeline): LLM-first pipeline instance.
            default_pipeline (PipelineName): Default pipeline when caller does not specify one.
        """
        self._pipelines: dict[PipelineName, DocumentPipeline] = {
            "ocr": ocr_pipeline,
            "llm": llm_pipeline,
        }
        self.default_pipeline: PipelineName = default_pipeline

    def get_pipeline(self, pipeline_name: PipelineName) -> DocumentPipeline:
        """
        Resolve a concrete pipeline by name.

        Args:
            pipeline_name (PipelineName): Requested pipeline key.

        Returns:
            DocumentPipeline: Resolved pipeline implementation.
        """
        return self._pipelines[pipeline_name]

    def run_uploaded_document(
        self,
        pipeline_name: PipelineName,
        *,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        trace_id: str | None = None,
    ) -> tuple[str, dict[str, Any], float, StageTimings]:
        """
        Run a document through the selected pipeline.

        Args:
            pipeline_name (PipelineName): Pipeline key (`ocr` or `llm`).
            file_bytes (bytes): Uploaded file bytes.
            filename (str | None): Uploaded filename.
            content_type (str | None): Uploaded MIME type.
            trace_id (str | None): Optional trace id to correlate request logs.

        Returns:
            tuple[str, dict[str, Any], float, StageTimings]: Document type,
            normalized payload, total elapsed time, and per-stage elapsed timings.
        """
        logger.info(
            "Dispatching request | trace_id=%s | pipeline=%s",
            trace_id,
            pipeline_name,
        )
        pipeline = self.get_pipeline(pipeline_name)
        return pipeline.run_uploaded_document(
            file_bytes=file_bytes,
            filename=filename,
            content_type=content_type,
            trace_id=trace_id,
        )
