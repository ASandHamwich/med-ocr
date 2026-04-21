"""Shared document loading helpers for API pipelines."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from pdf2image import convert_from_bytes
from PIL import Image, ImageOps, UnidentifiedImageError

PDF_MIME_TYPE = "application/pdf"
SUPPORTED_IMAGE_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg"}
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


class DocumentLoadError(ValueError):
    """Raised when an uploaded document cannot be decoded into page images."""


def load_document(
    file_bytes: bytes,
    filename: str,
    content_type: str | None = None,
    dpi: int = 200,
    format: str = "ppm",
) -> list[Image.Image]:
    """
    Decode an uploaded document into RGB page images.

    Supported uploads:
    - PDF (multi-page via `pdf2image`)
    - PNG/JPG/JPEG (single page)

    Type detection prefers MIME type, with filename suffix as fallback.

    Args:
        file_bytes (bytes): Uploaded file bytes.
        filename (str): Uploaded filename.
        content_type (str | None): Optional MIME type from request metadata.
        dpi (int): Rasterization DPI used for PDF conversion.
        format (str): Raster output format passed to `pdf2image`.

    Returns:
        list[Image.Image]: Ordered list of RGB PIL pages.

    Raises:
        DocumentLoadError: If file type is unsupported or decoding fails.
    """
    suffix = Path(filename).suffix.lower()
    is_pdf = content_type == PDF_MIME_TYPE or suffix == ".pdf"
    is_supported_image = (
        content_type in SUPPORTED_IMAGE_MIME_TYPES or suffix in SUPPORTED_IMAGE_SUFFIXES
    )

    if is_pdf:
        return _load_pdf(file_bytes=file_bytes, dpi=dpi, format=format)

    if is_supported_image:
        return _load_image(file_bytes=file_bytes)

    raise DocumentLoadError("unsupported_file_type")


def _load_pdf(file_bytes: bytes, *, dpi: int, format: str) -> list[Image.Image]:
    """
    Convert a PDF payload into RGB page images.

    Args:
        file_bytes (bytes): PDF bytes.
        dpi (int): Rasterization DPI.
        format (str): Raster format for `pdf2image`.

    Returns:
        list[Image.Image]: RGB PIL pages.

    Raises:
        DocumentLoadError: If PDF decoding fails.
    """
    try:
        pages = convert_from_bytes(file_bytes, dpi=dpi, fmt=format)
    except Exception as exc:  # pdf2image raises multiple backend-specific errors.
        raise DocumentLoadError("invalid_pdf_file") from exc

    return [page.convert("RGB") for page in pages]


def _load_image(file_bytes: bytes) -> list[Image.Image]:
    """
    Decode a raster image payload into one RGB page.

    Args:
        file_bytes (bytes): Image bytes.

    Returns:
        list[Image.Image]: Single-item RGB page list.

    Raises:
        DocumentLoadError: If image decoding fails.
    """
    try:
        image = Image.open(BytesIO(file_bytes))
        # Preserve intended orientation where EXIF tags are present.
        image = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError as exc:
        raise DocumentLoadError("invalid_image_file") from exc

    return [image]
