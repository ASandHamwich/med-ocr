from abc import ABC, abstractmethod
from src.ocr.result import OCRDocumentResult

class BaseExtractor(ABC):
    """
    Base interface for all document extractors.
    """
    document_type: str

    @abstractmethod
    def extract(self, ocr_result: OCRDocumentResult) -> dict:
        """
        Extract raw field values from OCR output.
        Returns raw strings / booleans / None.
        Normalization should happen later.

        Args:
            ocr_result (OCRDocumentResult): Results from OCR in preceding steps.
        """
        pass