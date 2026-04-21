"""End-to-end OCR pipeline orchestration for API requests."""

import time
from uuid import uuid4
from typing import Any

from PIL import Image

from src.classification.document_classifier import DocumentClassifier
from src.extraction.registry import EXTRACTOR_REGISTRY
from src.normalisation.builder import build_final_json
from src.ocr.engine.base import OCREngine
from src.preprocessing.image_checking import page_quality_metrics
from src.preprocessing.pipeline import build_preprocessor_for_engine
from src.utils.document_loading import load_document
from src.utils.logger import get_logger

logger = get_logger(__name__)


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

        logger.info(
            "OCR pipeline configured | engine=%s | pdf_dpi=%s | pdf_format=%s",
            getattr(self.ocr_engine, "name", "default"),
            self.pdf_dpi,
            self.pdf_format,
        )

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

    def run(
        self,
        pages: list[Image.Image],
        *,
        trace_id: str | None = None,
    ) -> tuple[str, dict[str, Any], float, dict[str, float]]:
        """
        Execute the full OCR workflow for a document image list.

        Args:
            pages (list[Image.Image]): Input document pages as PIL images.
            trace_id (str | None): Optional trace id to correlate logs across API and pipeline.

        Returns:
            tuple[str, dict[str, Any], float, dict[str, float]]: Classified document
            type, normalized payload, total runtime in seconds, and per-stage timings.

        Raises:
            ValueError: If no pages are provided or classification cannot map to a supported type.
        """
        if not pages:
            raise ValueError("No pages were loaded from the uploaded document.")

        run_id = trace_id or uuid4().hex[:8]
        start_time = time.perf_counter()
        engine_name = getattr(self.ocr_engine, "name", "default")
        stage_timings: dict[str, float] = {}

        logger.info(
            "OCR pipeline [%s] started | pages=%s | engine=%s",
            run_id,
            len(pages),
            engine_name,
        )
        logger.debug(
            "OCR pipeline [%s] page_sizes=%s",
            run_id,
            self._summarize_pages(pages),
        )

        try:
            logger.info("OCR pipeline [%s] stage=quality_check", run_id)
            quality_check_start = time.perf_counter()
            metrics = page_quality_metrics(pages[0])
            stage_timings["quality_check"] = time.perf_counter() - quality_check_start
            logger.debug("OCR pipeline [%s] quality_metrics=%s", run_id, metrics)

            logger.info("OCR pipeline [%s] stage=preprocessor_build", run_id)
            preprocessor_build_start = time.perf_counter()
            preprocessor = build_preprocessor_for_engine(
                engine_name,
                self.preprocessing_config,
                metrics,
            )
            stage_timings["preprocessor_build"] = (
                time.perf_counter() - preprocessor_build_start
            )

            logger.info("OCR pipeline [%s] stage=preprocessing", run_id)
            preprocess_start = time.perf_counter()
            processed_pages, _ = preprocessor.run_pages(pages)
            preprocess_elapsed = time.perf_counter() - preprocess_start
            stage_timings["preprocessing"] = preprocess_elapsed
            logger.info(
                "OCR pipeline [%s] stage=preprocessing_completed | elapsed=%.2fs | pages=%s",
                run_id,
                preprocess_elapsed,
                len(processed_pages),
            )

            logger.info("OCR pipeline [%s] stage=ocr_request", run_id)
            ocr_start = time.perf_counter()
            ocr_result = self.ocr_engine.run_document(processed_pages)
            ocr_elapsed = time.perf_counter() - ocr_start
            stage_timings["ocr"] = ocr_elapsed
            logger.info(
                "OCR pipeline [%s] stage=ocr_response | elapsed=%.2fs | pages=%s | avg_confidence=%s",
                run_id,
                ocr_elapsed,
                len(ocr_result.pages),
                ocr_result.avg_confidence,
            )

            logger.info("OCR pipeline [%s] stage=classification", run_id)
            classification_start = time.perf_counter()
            classification = self.classifier.classify(ocr_result)
            stage_timings["classification"] = time.perf_counter() - classification_start
            logger.info(
                "OCR pipeline [%s] stage=classification_completed | document_type=%s",
                run_id,
                classification.document_type,
            )

            if classification.document_type is None:
                threshold = getattr(self.classifier, "min_score_threshold", None)
                logger.warning(
                    "OCR pipeline [%s] classification unsupported | threshold=%s | scores=%s",
                    run_id,
                    threshold,
                    classification.scores,
                )
                raise ValueError(
                    "Unsupported document type: no class met min_score_threshold="
                    f"{threshold}. Scores={classification.scores}"
                )

            extractor = EXTRACTOR_REGISTRY[classification.document_type]
            extract_with_pages = getattr(extractor, "extract_with_pages", None)
            logger.info(
                "OCR pipeline [%s] stage=extraction | extractor=%s",
                run_id,
                extractor.__class__.__name__,
            )
            extraction_start = time.perf_counter()
            if classification.document_type == "referral_letter" and callable(
                extract_with_pages
            ):
                raw_fields = extract_with_pages(ocr_result, processed_pages)
            else:
                raw_fields = extractor.extract(ocr_result)
            stage_timings["extraction"] = time.perf_counter() - extraction_start
            logger.debug(
                "OCR pipeline [%s] raw_extraction_keys=%s",
                run_id,
                sorted(raw_fields.keys()),
            )

            logger.info("OCR pipeline [%s] stage=normalization", run_id)
            normalization_start = time.perf_counter()
            final_json = build_final_json(classification.document_type, raw_fields)
            stage_timings["normalization"] = time.perf_counter() - normalization_start
            total_time = time.perf_counter() - start_time

            logger.info(
                "OCR pipeline [%s] completed | document_type=%s | total_time=%.2fs",
                run_id,
                classification.document_type,
                total_time,
            )
            logger.debug(
                "OCR pipeline [%s] normalized_output_keys=%s",
                run_id,
                sorted(final_json.keys()),
            )
            return classification.document_type, final_json, total_time, stage_timings
        except Exception:
            logger.exception("OCR pipeline [%s] failed", run_id)
            raise

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        *,
        trace_id: str | None = None,
    ) -> tuple[str, dict[str, Any], float, dict[str, float]]:
        """
        Load an uploaded file and process it through the full OCR pipeline.

        Args:
            file_bytes (bytes): Raw uploaded file bytes.
            filename (str | None): Uploaded file name.
            content_type (str | None): Uploaded MIME content type.
            trace_id (str | None): Optional trace id to correlate logs across API and pipeline.

        Returns:
            tuple[str, dict[str, Any], float, dict[str, float]]: Classified document
            type, normalized payload, total runtime in seconds, and per-stage timings.
        """
        run_id = trace_id or uuid4().hex[:8]
        logger.info(
            "OCR pipeline [%s] stage=document_ingestion_started | filename=%s | content_type=%s | bytes=%s",
            run_id,
            filename,
            content_type,
            len(file_bytes),
        )
        document_loading_start = time.perf_counter()
        pages = load_document(
            file_bytes=file_bytes,
            filename=filename,
            content_type=content_type,
            dpi=self.pdf_dpi,
            format=self.pdf_format,
        )
        document_loading_elapsed = time.perf_counter() - document_loading_start
        logger.info(
            "OCR pipeline [%s] stage=document_rendering_completed | rendered_pages=%s | dpi=%s | format=%s",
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
