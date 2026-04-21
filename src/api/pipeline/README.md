# Pipeline Orchestration

This folder contains the request-level orchestration layer for document processing.

## Files

- `base.py`
  - Shared `DocumentPipeline` protocol:
    - `run_uploaded_document(file_bytes, filename, content_type, trace_id=...)`
    - returns `(document_type, final_json, total_time, stage_timings)`
- `dispatcher.py`
  - `PipelineDispatcher` for selecting `ocr` vs `llm` implementation.
- `ocr_pipeline.py`
  - Classical OCR orchestration:
    - document load
    - quality check
    - engine-specific preprocessor build
    - preprocessing
    - OCR engine run
    - rule-based classification
    - extractor dispatch
    - normalization
- `llm_pipeline.py`
  - LLM-first orchestration:
    - document load/render
    - LLM classification
    - extraction prompt by predicted type
    - extraction validation
    - normalization

## Design Notes

- Pipelines share output contract but keep independent internals.
- Both pipelines emit `stage_timings` for observability.
- `trace_id` is passed through logs to correlate route + pipeline logs.

## Extension Points

- Add a new pipeline mode:
  1. implement `DocumentPipeline`
  2. register in `PipelineDispatcher`
  3. wire instance in `api/main.py`
