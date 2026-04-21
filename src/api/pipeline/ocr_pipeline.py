"""End-to-end OCR pipeline orchestration for API requests."""

import time
from typing import Any

from PIL import Image

from src.classification.document_classifier import DocumentClassifier
from src.extraction.registry import EXTRACTOR_REGISTRY
from src.normalisation.builder import build_final_json
from src.ocr.engine.base import OCREngine
from src.preprocessing.image_checking import page_quality_metrics
from src.preprocessing.pipeline import build_preprocessor_for_engine
from src.utils.document_loading import load_document


class OCRPipeline:
    """Run document loading, preprocessing, OCR, classification, extraction, and normalization."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        classifier: DocumentClassifier,
        preprocessing_config: dict[str, Any],
        document_loading_config: dict[str, Any] | None = None,
    ):
        """
        Initialize the OCR pipeline with startup-scoped dependencies.

        Args:
            ocr_engine (OCREngine): OCR engine implementation.
            classifier (DocumentClassifier): Rule-based document classifier.
            preprocessing_config (dict[str, Any]): YAML-derived preprocessing configuration.
            document_loading_config (dict[str, Any] | None): Optional PDF/image loading
                options, for example `pdf_dpi` and `pdf_format`.
        """
        self.ocr_engine = ocr_engine
        self.classifier = classifier
        self.preprocessing_config = preprocessing_config
        self.document_loading_config = document_loading_config or {}

        self.pdf_dpi = int(self.document_loading_config.get("pdf_dpi", 200))
        self.pdf_format = str(self.document_loading_config.get("pdf_format", "ppm"))

        if self.pdf_dpi <= 0:
            raise ValueError("document_loading_config.pdf_dpi must be > 0")
        if not self.pdf_format.strip():
            raise ValueError("document_loading_config.pdf_format must be non-empty")

    def run(self, pages: list[Image.Image]) -> tuple[str, dict[str, Any], float]:
        """
        Execute the full OCR workflow for a document image list.

        Args:
            pages (list[Image.Image]): Input document pages as PIL images.

        Returns:
            tuple[str, dict[str, Any], float]: Classified document type, normalized payload, and total runtime in seconds.

        Raises:
            ValueError: If no pages are provided or classification cannot map to a supported type.
        """
        if not pages:
            raise ValueError("No pages were loaded from the uploaded document.")

        start_time = time.time()

        engine_name = getattr(self.ocr_engine, "name", "default")
        metrics = page_quality_metrics(pages[0])
        preprocessor = build_preprocessor_for_engine(
            engine_name,
            self.preprocessing_config,
            metrics,
        )
        processed_pages, _ = preprocessor.run_pages(pages)

        ocr_result = self.ocr_engine.run_document(processed_pages)

        classification = self.classifier.classify(ocr_result)
        if classification.document_type is None:
            threshold = getattr(self.classifier, "min_score_threshold", None)
            raise ValueError(
                "Unsupported document type: no class met min_score_threshold="
                f"{threshold}. Scores={classification.scores}"
            )

        extractor = EXTRACTOR_REGISTRY[classification.document_type]
        extract_with_pages = getattr(extractor, "extract_with_pages", None)
        if classification.document_type == "referral_letter" and callable(
            extract_with_pages
        ):
            raw_fields = extract_with_pages(ocr_result, processed_pages)
        else:
            raw_fields = extractor.extract(ocr_result)

        final_json = build_final_json(classification.document_type, raw_fields)
        total_time = time.time() - start_time

        return classification.document_type, final_json, total_time

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
    ) -> tuple[str, dict[str, Any], float]:
        """
        Load an uploaded file and process it through the full OCR pipeline.

        Args:
            file_bytes (bytes): Raw uploaded file bytes.
            filename (str | None): Uploaded file name.
            content_type (str | None): Uploaded MIME content type.

        Returns:
            tuple[str, dict[str, Any], float]: Classified document type, normalized payload, and total runtime in seconds.
        """
        pages = load_document(
            file_bytes=file_bytes,
            filename=filename,
            content_type=content_type,
            dpi=self.pdf_dpi,
            format=self.pdf_format,
        )
        return self.run(pages)
