# Utilities

Shared helper modules used across API, pipelines, OCR adapters, and evaluation.

## Files

- `config.py`
  - YAML loader with strict mapping checks.
- `logger.py`
  - logging setup from YAML `dictConfig`.
  - helper to get named loggers.
- `document_loading.py`
  - uploaded document decoding:
    - PDF -> list of rendered PIL pages
    - image -> single page list
- `image_handling.py`
  - PIL <-> NumPy conversion helpers
  - channel normalization helpers (`ensure_grayscale`, `ensure_three_channel`)

## Notes

- `document_loading.py` is shared by both OCR and LLM pipelines to keep ingestion behavior consistent.
- `ensure_three_channel(...)` is used by Paddle adapter before inference to enforce expected input shape without coupling preprocessing to engine-specific constraints.
