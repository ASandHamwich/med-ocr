"""End-to-end OCR pipeline orchestration for API requests."""

import time

from src.extraction.registry import EXTRACTOR_REGISTRY
from src.normalisation.builder import build_final_json
from src.ocr.engine.base import OCREngine
from src.classification.document_classifier import DocumentClassifier
from src.preprocessing.image_preprocessing import ImagePreprocessor

from PIL import Image


class OCRPipeline:
    """Run preprocessing, OCR, classification, extraction, and normalization."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        classifier: DocumentClassifier,
        preprocessor: ImagePreprocessor,
    ):
        """
        Initialize the OCR pipeline with injected core components.

        Args:
            ocr_engine (OCREngine): OCR engine implementation.
            classifier (DocumentClassifier): Rule-based document classifier.
            preprocessor (ImagePreprocessor): Configured image preprocessor.
        """
        self.ocr_engine = ocr_engine
        self.classifier = classifier
        self.preprocessor = preprocessor

    def run(self, pages: list[Image.Image]) -> tuple[str, dict, float]:
        """
        Execute the full OCR workflow for a document image list.

        Args:
            pages (list[Image.Image]): Input document pages as PIL images.

        Returns:
            tuple[str, dict, float]: Classified document type, normalized payload, and total runtime in seconds.

        Raises:
            ValueError: If classification cannot map to a supported document type.
        """
        start_time = time.time()

        # 1. Preprocessing
        processed_pages, _ = self.preprocessor.run_pages(pages)

        # 2. OCR
        ocr_result = self.ocr_engine.run_document(processed_pages)

        # 3. Classification
        classification = self.classifier.classify(ocr_result)

        if classification.document_type is None:
            raise ValueError("Unsupported document type")

        # 4. Extraction
        extractor = EXTRACTOR_REGISTRY[classification.document_type]
        raw_fields = extractor.extract(ocr_result)

        # 5. Normalization
        final_json = build_final_json(classification.document_type, raw_fields)

        total_time = time.time() - start_time

        return classification.document_type, final_json, total_time
