# OCR Engines

This folder contains OCR engine adapters that normalize third-party outputs into shared OCR dataclasses.

## Files

- `base.py`
  - `OCREngine` abstract contract:
    - `run_page(...)`
    - default `run_document(...)`
- `build.py`
  - Engine factory driven by `config/ocr.yaml` (`ocr.engine`).
- `paddleocr.py`
  - Paddle adapter.
  - Loads engine-specific YAML config.
  - Converts final inference input to 3-channel before calling Paddle.
  - Produces spans + reconstructed lines.
- `tesseract.py`
  - Tesseract adapter.
  - Loads engine-specific YAML config.
  - Uses `pytesseract.image_to_data`.
  - Produces spans + reconstructed lines.

## Config Interaction

- Global selection:
  - `config/ocr.yaml -> ocr.engine`
- Engine-specific settings:
  - `ocr.paddle.init_kwargs`, `ocr.paddle.ocr_kwargs`
  - `ocr.tesseract.lang`, `ocr.tesseract.psm`, `ocr.tesseract.image_to_data_kwargs`

## Adapter Responsibility

Adapters are the source of truth for converting provider-specific output shapes into:
- text
- confidence
- bbox polygons
- page metadata
