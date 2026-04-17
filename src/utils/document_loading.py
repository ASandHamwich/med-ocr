from pdf2image import convert_from_bytes
from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError
from pathlib import Path


class DocumentLoadError(ValueError):
    pass

def load_document(
        file_bytes: bytes,
        filename: str,
        content_type: str | None = None,
        dpi: int = 200,
        format: str = "ppm"
    ) -> list[Image.Image]:
        """
        Ingests and normalises an uploaded document into a list of RGB PIL images.

        - PDFs are converted into one PIL image per page;
        - PNG/JPG/JPEG are converted into a single-item list.

        Document format is determined by the document's content type; if not present, falls back onto the filename's extension.

        Args:
            file_bytes (bytes): Loaded image document in bytes. 
            filename (str): Loaded document name. 
            content_type (str | None = None): File content type; defaults to None if not present. 

        Returns:
            list[Image.Image]: List of PIL Image(s), from the ingested document.

        Raises:
            DocumentLoadError: Error occurred when ingesting the document; either an unsupported document type or invalid document.
        """
        suffix = Path(filename).suffix.lower()

        # Booleans to determine document format type
        is_pdf = content_type == "application/pdf" or suffix == ".pdf"
        is_image = (
            content_type in {"image/png", "image/jpeg", "image/jpg"}
            or suffix in {".png", ".jpg", ".jpeg"}
        )

        # Checking for PDF
        if is_pdf:
            try:
                pages = convert_from_bytes(file_bytes, dpi=dpi, fmt=format)

            except Exception as e:
                raise DocumentLoadError("invalid_pdf_file") from e
            
            return [page.convert("RGB") for page in pages]

        # Checking for image type (JPG/JPEG, PNG)
        elif is_image:
            try:
                image = Image.open(BytesIO(file_bytes))
                image = ImageOps.exif_transpose(image).convert("RGB") # fixing orientation based on EXIF tag if present
                return [image]
            
            except UnidentifiedImageError as e:
                raise DocumentLoadError("invalid_image_file") from e

        else:
            raise DocumentLoadError("unsupported_file_type")