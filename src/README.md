# Source Package Guide

`src/` contains the entire application runtime, separated by responsibility.

## Package Layout

- `api/`
  - FastAPI entrypoint and route definitions.
  - Startup wiring for engines/pipelines/classifier/evaluation.
  - Pipeline dispatcher (`ocr` vs `llm`).
- `classification/`
  - Rule-based classifier driven by `config/document_classifier.yaml`.
- `evaluation/`
  - SQLite-backed run tracking and field-level scoring.
- `extraction/`
  - Document-type extraction logic (`receipt`, `medical_certificate`, `referral_letter`).
- `llm/`
  - Provider-agnostic LLM interface + LiteLLM implementation + prompt/schema/validation helpers.
- `normalisation/`
  - Final response normalization functions used by both pipelines.
- `ocr/`
  - Shared OCR dataclasses, line reconstruction, and OCR engines.
- `preprocessing/`
  - OCR preprocessing stages and engine-aware pipeline builder.
- `utils/`
  - Generic support helpers: YAML loading, logging, image/document loading.

## Runtime Flow (High Level)

1. `src/api/main.py` initializes app resources.
2. `src/api/routes.py` accepts uploaded files and selects pipeline.
3. `src/api/pipeline/dispatcher.py` routes to:
   - `OCRPipeline` for classical OCR flow
   - `LLMPipeline` for model-driven flow
4. Output is normalized and returned with timing breakdown.
5. Optional evaluation rows are persisted to SQLite.
