from abc import ABC, abstractmethod
from src.ocr.result import OCRDocumentResult, OCRPageResult
from PIL import Image

class OCREngine(ABC):
    """
    Base class for OCR engines. 
    """
    name: str

    @abstractmethod
    def run_page(self, image: Image.Image, page_number: int = 1) -> OCRPageResult:
        pass

    def run_document(self, pages: list[Image.Image]) -> OCRDocumentResult:
        return OCRDocumentResult(
            pages=[self.run_page(page, i + 1) for i, page in enumerate(pages)]
        )