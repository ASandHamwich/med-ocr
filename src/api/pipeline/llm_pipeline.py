"""LLM-first document processing pipeline."""

import time
from typing import Any

from PIL import Image

from src.llm.base import BaseLLMClient
from src.llm.litellm_client import LiteLLMClient
from src.llm.prompts import (
    build_classification_prompt,
    build_extraction_prompt,
    get_system_prompt,
    load_prompt_config,
)
from src.llm.schemas import DocumentType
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
        self.prompt_config = load_prompt_config(
            self.llm_config.get("prompt_config_path", "config/llm_prompts.yaml")
        )

        self._client = llm_client

        if self.pdf_dpi <= 0:
            raise ValueError("document_loading_config.pdf_dpi must be > 0")
        if not self.pdf_format.strip():
            raise ValueError("document_loading_config.pdf_format must be non-empty")
        if self.max_pages <= 0:
            raise ValueError("llm.max_pages must be > 0")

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

        self._client = LiteLLMClient.from_config(self.llm_config)
        return self._client

    def run(self, pages: list[Image.Image]) -> tuple[DocumentType, dict[str, Any], float]:
        """
        Run LLM classification + extraction + normalization for a loaded document.

        Args:
            pages (list[Image.Image]): Ordered document pages as PIL images.

        Returns:
            tuple[DocumentType, dict[str, Any], float]: Classified type, normalized payload, and runtime seconds.
        """
        if not pages:
            raise ValueError("No pages were loaded from the uploaded document.")

        start_time = time.time()
        selected_pages = pages[: self.max_pages]
        logger.info(
            "LLM pipeline started | pages=%s | using_pages=%s",
            len(pages),
            len(selected_pages),
        )

        classification_payload = self.client.complete_json(
            system_prompt=get_system_prompt(self.prompt_config),
            user_prompt=build_classification_prompt(self.prompt_config),
            page_images=selected_pages,
        )
        classification = validate_llm_classification(classification_payload)
        logger.info("LLM classification completed | document_type=%s", classification.document_type)

        if classification.document_type == "unsupported":
            total_time = time.time() - start_time
            logger.info("LLM pipeline completed | document_type=unsupported")
            return "unsupported", {}, total_time

        logger.info("LLM extraction started | document_type=%s", classification.document_type)
        extraction_payload = self.client.complete_json(
            system_prompt=get_system_prompt(self.prompt_config),
            user_prompt=build_extraction_prompt(
                classification.document_type,
                self.prompt_config,
            ),
            page_images=selected_pages,
        )

        extracted = validate_llm_extraction(
            classification.document_type,
            extraction_payload,
        )
        final_json = normalize_llm_output(extracted.document_type, extracted.fields)
        total_time = time.time() - start_time

        logger.info(
            "LLM pipeline completed | document_type=%s | total_time=%.2fs",
            extracted.document_type,
            total_time,
        )
        return extracted.document_type, final_json, total_time

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
    ) -> tuple[DocumentType, dict[str, Any], float]:
        """
        Load uploaded file and process it through LLM pipeline.

        Args:
            file_bytes (bytes): Uploaded file bytes.
            filename (str | None): Uploaded filename.
            content_type (str | None): MIME type from request.

        Returns:
            tuple[DocumentType, dict[str, Any], float]: Classified type, normalized payload, and runtime seconds.
        """
        pages = load_document(
            file_bytes=file_bytes,
            filename=filename or "uploaded_document",
            content_type=content_type,
            dpi=self.pdf_dpi,
            format=self.pdf_format,
        )
        logger.info("LLM page rendering complete | rendered_pages=%s", len(pages))
        return self.run(pages)
