# API Layer

This package defines the FastAPI application boundary and request orchestration.

## Files

- `main.py`
  - FastAPI app setup with lifespan startup.
  - Initializes:
    - OCR engine
    - classifier
    - OCR pipeline
    - LLM pipeline
    - pipeline dispatcher
    - evaluation database readiness
- `depends.py`
  - Dependency providers for:
    - `PipelineDispatcher`
    - `EvaluationSettings`
- `routes.py`
  - `POST /ocr` endpoint.
  - Handles:
    - file upload
    - optional pipeline selection
    - optional evaluation labels
    - pipeline dispatch
    - response shaping
    - evaluation persistence
- `pipeline/`
  - Pipeline protocol, dispatcher, and concrete OCR/LLM orchestrators.

## Request Flow

1. Parse multipart form (`file` + optional eval fields).
2. Resolve pipeline (`query ?pipeline` or configured default).
3. Execute selected pipeline through dispatcher.
4. Return structured output with total time + stage timings.
5. Persist evaluation record if enabled.

## Endpoint Contract

- Path: `/ocr`
- Method: `POST`
- Required form field:
  - `file`
- Optional query:
  - `pipeline=ocr|llm`
- Optional form:
  - `ground_truth_document_type`
  - `ground_truth_json`
  - `evaluation_notes`
