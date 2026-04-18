"""Unit tests for document loading utilities."""

from __future__ import annotations

from io import BytesIO
import pytest
from PIL import Image

from src.utils.document_loading import DocumentLoadError, load_document


def _image_bytes(fmt: str = "PNG", mode: str = "RGB", size: tuple[int, int] = (20, 10)) -> bytes:
    """Create an in-memory image and return encoded bytes."""
    image = Image.new(mode, size, color=(120, 180, 200) if mode in {"RGB", "RGBA"} else 120)
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_load_document_reads_png_with_content_type() -> None:
    file_bytes = _image_bytes(fmt="PNG", mode="RGB", size=(32, 24))

    pages = load_document(file_bytes, filename="upload.bin", content_type="image/png")

    assert len(pages) == 1
    assert pages[0].mode == "RGB"
    assert pages[0].size == (32, 24)


def test_load_document_falls_back_to_filename_suffix_for_images() -> None:
    file_bytes = _image_bytes(fmt="JPEG", mode="RGB", size=(18, 12))

    pages = load_document(file_bytes, filename="scan.jpg", content_type=None)

    assert len(pages) == 1
    assert pages[0].mode == "RGB"
    assert pages[0].size == (18, 12)


def test_load_document_raises_for_invalid_image() -> None:
    with pytest.raises(DocumentLoadError, match="invalid_image_file"):
        load_document(b"not-an-image", filename="broken.jpg", content_type="image/jpeg")


def test_load_document_raises_for_unsupported_type() -> None:
    with pytest.raises(DocumentLoadError, match="unsupported_file_type"):
        load_document(b"anything", filename="notes.txt", content_type="text/plain")


def test_load_document_pdf_uses_converter_and_returns_rgb_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_convert_from_bytes(file_bytes: bytes, dpi: int, fmt: str) -> list[Image.Image]:
        captured["file_bytes"] = file_bytes
        captured["dpi"] = dpi
        captured["fmt"] = fmt
        return [Image.new("L", (5, 7), color=128), Image.new("RGB", (3, 4), color=(1, 2, 3))]

    monkeypatch.setattr("src.utils.document_loading.convert_from_bytes", fake_convert_from_bytes)

    pages = load_document(b"%PDF-mock", filename="doc.pdf", content_type="application/pdf", dpi=300, format="jpeg")

    assert captured == {"file_bytes": b"%PDF-mock", "dpi": 300, "fmt": "jpeg"}
    assert len(pages) == 2
    assert [page.mode for page in pages] == ["RGB", "RGB"]
    assert [page.size for page in pages] == [(5, 7), (3, 4)]


def test_load_document_wraps_pdf_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_convert_from_bytes(*_args: object, **_kwargs: object) -> list[Image.Image]:
        raise RuntimeError("conversion failed")

    monkeypatch.setattr("src.utils.document_loading.convert_from_bytes", fake_convert_from_bytes)

    with pytest.raises(DocumentLoadError, match="invalid_pdf_file"):
        load_document(b"%PDF-bad", filename="bad.pdf", content_type="application/pdf")


def test_load_document_detects_pdf_by_filename_when_content_type_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_convert_from_bytes(file_bytes: bytes, dpi: int, fmt: str) -> list[Image.Image]:
        assert file_bytes == b"%PDF-fallback"
        assert dpi == 200
        assert fmt == "ppm"
        return [Image.new("RGB", (9, 11), color=(10, 20, 30))]

    monkeypatch.setattr("src.utils.document_loading.convert_from_bytes", fake_convert_from_bytes)

    pages = load_document(b"%PDF-fallback", filename="fallback.pdf", content_type=None)

    assert len(pages) == 1
    assert pages[0].mode == "RGB"
    assert pages[0].size == (9, 11)


def test_load_document_prefers_image_mime_type_even_when_extension_is_unknown() -> None:
    file_bytes = _image_bytes(fmt="PNG", mode="RGB", size=(21, 13))

    pages = load_document(file_bytes, filename="blob.data", content_type="image/png")

    assert len(pages) == 1
    assert pages[0].mode == "RGB"
    assert pages[0].size == (21, 13)
