"""LLM-first document processing pipeline."""

from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

from PIL import Image

from src.api.pipeline.base import StageTimings
from src.llm.base import BaseLLMClient
from src.llm.litellm_client import LiteLLMClient
from src.llm.prompts import (
    build_classification_prompt,
    build_extraction_prompt,
    get_system_prompt,
    load_prompt_config,
)
from src.llm.schemas import DocumentType, LLMClassificationResult, LLMExtractionResult
from src.llm.validation import (
    normalize_llm_output,
    validate_llm_classification,
    validate_llm_extraction,
)
from src.utils.document_loading import load_document
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LLMPipeline:
    """Run document classification and extraction using an LLM as the main reasoning layer."""

    def __init__(
        self,
        *,
        llm_config: dict[str, Any],
        document_loading_config: dict[str, Any] | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        """
        Initialize the LLM pipeline.

        Args:
            llm_config (dict[str, Any]): Config values for LLM client and pipeline behavior.
            document_loading_config (dict[str, Any] | None): Optional PDF/image loading options.
            llm_client (BaseLLMClient | None): Optional injected LLM client (useful for tests).
        """
        self.llm_config = llm_config or {}
        self.document_loading_config = document_loading_config or {}

        self.pdf_dpi = int(self.document_loading_config.get("pdf_dpi", 200))
        self.pdf_format = str(self.document_loading_config.get("pdf_format", "ppm"))
        self.max_pages = int(self.llm_config.get("max_pages", 5))
        self.enabled = bool(self.llm_config.get("enabled", True))
        self.client_name = str(self.llm_config.get("client", "litellm")).strip().lower()
        self.prompt_config_path = self.llm_config.get(
            "prompt_config_path",
            "config/llm_prompts.yaml",
        )
        self.prompt_config = load_prompt_config(self.prompt_config_path)

        self._client = llm_client

        if self.pdf_dpi <= 0:
            raise ValueError("document_loading_config.pdf_dpi must be > 0")
        if not self.pdf_format.strip():
            raise ValueError("document_loading_config.pdf_format must be non-empty")
        if self.max_pages <= 0:
            raise ValueError("llm.max_pages must be > 0")

        logger.info(
            "LLM pipeline configured | enabled=%s | client=%s | max_pages=%s | prompt_config=%s",
            self.enabled,
            self.client_name,
            self.max_pages,
            self.prompt_config_path,
        )

    @property
    def client(self) -> BaseLLMClient:
        """
        Lazily initialize and cache the configured LLM client.

        Returns:
            BaseLLMClient: Active LLM client implementation.

        Raises:
            ValueError: If pipeline is disabled or unsupported client is configured.
        """
        if not self.enabled:
            raise ValueError("LLM pipeline is disabled in configuration.")

        if self._client is not None:
            return self._client

        if self.client_name != "litellm":
            raise ValueError(f"Unsupported llm.client '{self.client_name}'.")

        logger.info(
            "LLM pipeline initialising client | provider=%s",
            self.client_name,
        )
        self._client = LiteLLMClient.from_config(self.llm_config)
        return self._client

    @staticmethod
    def _summarize_pages(pages: list[Image.Image]) -> list[tuple[int, int]]:
        """
        Produce compact page-size metadata for debug logging.

        Args:
            pages (list[Image.Image]): Ordered page images.

        Returns:
            list[tuple[int, int]]: Sequence of `(width, height)` tuples.
        """
        return [page.size for page in pages]

    def _run_classification_request(
        self,
        pages: list[Image.Image],
        run_id: str,
        stage_timings: StageTimings,
    ) -> dict[str, Any]:
        """
        Send the classification request to the LLM and record elapsed timing.

        Args:
            pages (list[Image.Image]): Selected page images passed to the LLM.
            run_id (str): Correlation id used in pipeline logs.
            stage_timings (StageTimings): Mutable timing map updated in place.

        Returns:
            dict[str, Any]: Raw JSON payload returned by the LLM client.
        """
        logger.info("LLM pipeline [%s] stage=classification_request", run_id)
        classification_start = time.perf_counter()
        classification_payload = self.client.complete_json(
            system_prompt=get_system_prompt(self.prompt_config),
            user_prompt=build_classification_prompt(self.prompt_config),
            page_images=pages,
        )
        classification_elapsed = time.perf_counter() - classification_start
        stage_timings["classification"] = classification_elapsed
        logger.info(
            "LLM pipeline [%s] stage=classification_response | elapsed=%.2fs",
            run_id,
            classification_elapsed,
        )
        logger.debug(
            "LLM pipeline [%s] classification_payload_keys=%s",
            run_id,
            sorted(classification_payload.keys()),
        )
        return classification_payload

    def _validate_classification(
        self,
        payload: dict[str, Any],
        run_id: str,
        stage_timings: StageTimings,
    ) -> LLMClassificationResult:
        """
        Validate and coerce classification payload into canonical schema.

        Args:
            payload (dict[str, Any]): Raw LLM classification response payload.
            run_id (str): Correlation id used in pipeline logs.
            stage_timings (StageTimings): Mutable timing map updated in place.

        Returns:
            LLMClassificationResult: Typed classification result.
        """
        logger.info("LLM pipeline [%s] stage=classification_validation", run_id)
        validation_start = time.perf_counter()
        classification = validate_llm_classification(payload)
        stage_timings["classification_validation"] = (
            time.perf_counter() - validation_start
        )
        logger.info(
            "LLM pipeline [%s] stage=classification_completed | document_type=%s",
            run_id,
            classification.document_type,
        )
        return classification

    def _run_extraction_request(
        self,
        document_type: DocumentType,
        pages: list[Image.Image],
        run_id: str,
        stage_timings: StageTimings,
    ) -> dict[str, Any]:
        """
        Send a document-type-specific extraction request to the LLM.

        Args:
            document_type (DocumentType): Classified document label.
            pages (list[Image.Image]): Selected page images passed to the LLM.
            run_id (str): Correlation id used in pipeline logs.
            stage_timings (StageTimings): Mutable timing map updated in place.

        Returns:
            dict[str, Any]: Raw extraction payload returned by the LLM client.
        """
        logger.info(
            "LLM pipeline [%s] stage=extraction_request | document_type=%s",
            run_id,
            document_type,
        )
        extraction_start = time.perf_counter()
        extraction_payload = self.client.complete_json(
            system_prompt=get_system_prompt(self.prompt_config),
            user_prompt=build_extraction_prompt(document_type, self.prompt_config),
            page_images=pages,
        )
        extraction_elapsed = time.perf_counter() - extraction_start
        stage_timings["extraction"] = extraction_elapsed
        logger.info(
            "LLM pipeline [%s] stage=extraction_response | elapsed=%.2fs",
            run_id,
            extraction_elapsed,
        )
        logger.debug(
            "LLM pipeline [%s] extraction_payload_keys=%s",
            run_id,
            sorted(extraction_payload.keys()),
        )
        return extraction_payload

    def _validate_extraction(
        self,
        document_type: DocumentType,
        payload: dict[str, Any],
        run_id: str,
        stage_timings: StageTimings,
    ) -> LLMExtractionResult:
        """
        Validate and coerce extraction payload into canonical schema.

        Args:
            document_type (DocumentType): Classified document label.
            payload (dict[str, Any]): Raw LLM extraction response payload.
            run_id (str): Correlation id used in pipeline logs.
            stage_timings (StageTimings): Mutable timing map updated in place.

        Returns:
            LLMExtractionResult: Typed extraction result for normalization.
        """
        logger.info("LLM pipeline [%s] stage=extraction_validation", run_id)
        validation_start = time.perf_counter()
        extracted = validate_llm_extraction(document_type, payload)
        stage_timings["extraction_validation"] = time.perf_counter() - validation_start
        return extracted

    def _run_normalization(
        self,
        extracted: LLMExtractionResult,
        run_id: str,
        stage_timings: StageTimings,
    ) -> dict[str, Any]:
        """
        Normalize validated extraction fields into final API response shape.

        Args:
            extracted (LLMExtractionResult): Typed extraction payload.
            run_id (str): Correlation id used in pipeline logs.
            stage_timings (StageTimings): Mutable timing map updated in place.

        Returns:
            dict[str, Any]: Final normalized API payload.
        """
        logger.info("LLM pipeline [%s] stage=normalization", run_id)
        normalization_start = time.perf_counter()
        final_json = normalize_llm_output(extracted.document_type, extracted.fields)
        stage_timings["normalization"] = time.perf_counter() - normalization_start
        return final_json

    def run(
        self,
        pages: list[Image.Image],
        *,
        trace_id: str | None = None,
    ) -> tuple[DocumentType, dict[str, Any], float, StageTimings]:
        """
        Run LLM classification + extraction + normalization for a loaded document.

        Args:
            pages (list[Image.Image]): Ordered document pages as PIL images.
            trace_id (str | None): Optional trace id to correlate logs across stages.

        Returns:
            tuple[DocumentType, dict[str, Any], float, StageTimings]: Classified type,
            normalized payload, total runtime seconds, and per-stage timings.
        """
        if not pages:
            raise ValueError("No pages were loaded from the uploaded document.")

        run_id = trace_id or uuid4().hex[:8]
        start_time = time.perf_counter()
        selected_pages = pages[: self.max_pages]
        stage_timings: StageTimings = {}

        logger.info(
            "LLM pipeline [%s] started | pages=%s | using_pages=%s",
            run_id,
            len(pages),
            len(selected_pages),
        )
        logger.debug(
            "LLM pipeline [%s] page_sizes=%s",
            run_id,
            self._summarize_pages(selected_pages),
        )

        try:
            # Stage 1: Classification
            classification_payload = self._run_classification_request(
                selected_pages,
                run_id,
                stage_timings,
            )
            # Validation
            classification = self._validate_classification(
                classification_payload,
                run_id,
                stage_timings,
            )

            if classification.document_type == "unsupported":
                # Unsupported short-circuits extraction/normalization and returns an empty payload.
                total_time = time.perf_counter() - start_time
                logger.info(
                    "LLM pipeline [%s] completed | document_type=unsupported | total_time=%.2fs",
                    run_id,
                    total_time,
                )
                return "unsupported", {}, total_time, stage_timings

            # Stage 2: Extraction
            extraction_payload = self._run_extraction_request(
                classification.document_type,
                selected_pages,
                run_id,
                stage_timings,
            )
            # Validation
            extracted = self._validate_extraction(
                classification.document_type,
                extraction_payload,
                run_id,
                stage_timings,
            )
            # Stage 3: Normalisation
            final_json = self._run_normalization(extracted, run_id, stage_timings)
            total_time = time.perf_counter() - start_time

            logger.info(
                "LLM pipeline [%s] completed | document_type=%s | total_time=%.2fs",
                run_id,
                extracted.document_type,
                total_time,
            )
            logger.debug(
                "LLM pipeline [%s] normalized_output_keys=%s",
                run_id,
                sorted(final_json.keys()),
            )
            return extracted.document_type, final_json, total_time, stage_timings
        except Exception:
            logger.exception("LLM pipeline [%s] failed", run_id)
            raise

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        *,
        trace_id: str | None = None,
    ) -> tuple[DocumentType, dict[str, Any], float, StageTimings]:
        """
        Load uploaded file and process it through LLM pipeline.

        Args:
            file_bytes (bytes): Uploaded file bytes.
            filename (str | None): Uploaded filename.
            content_type (str | None): MIME type from request.
            trace_id (str | None): Optional trace id to correlate logs across API and pipeline.

        Returns:
            tuple[DocumentType, dict[str, Any], float, StageTimings]: Classified type,
            normalized payload, total runtime, and per-stage timings.
        """
        run_id = trace_id or uuid4().hex[:8]
        logger.info(
            "LLM pipeline [%s] stage=document_ingestion_started | filename=%s | content_type=%s | bytes=%s",
            run_id,
            filename,
            content_type,
            len(file_bytes),
        )
        document_loading_start = time.perf_counter()
        pages = load_document(
            file_bytes=file_bytes,
            filename=filename or "uploaded_document",
            content_type=content_type,
            dpi=self.pdf_dpi,
            format=self.pdf_format,
        )
        document_loading_elapsed = time.perf_counter() - document_loading_start
        logger.info(
            "LLM pipeline [%s] stage=document_rendering_completed | rendered_pages=%s | dpi=%s | format=%s",
            run_id,
            len(pages),
            self.pdf_dpi,
            self.pdf_format,
        )
        document_type, final_json, total_time, stage_timings = self.run(
            pages,
            trace_id=run_id,
        )
        stage_timings = {"document_loading": document_loading_elapsed, **stage_timings}
        return document_type, final_json, total_time, stage_timings
