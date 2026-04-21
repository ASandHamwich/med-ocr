# Configuration Guide

This folder contains all runtime YAML configuration used by API startup and pipeline execution.

## Files

- `ocr.yaml`
  - Global runtime config.
  - Controls:
    - default API pipeline (`api.default_pipeline`)
    - OCR engine (`ocr.engine`)
    - OCR engine settings (`ocr.paddle`, `ocr.tesseract`)
    - document loading (`ocr.document_loading`)
    - LLM settings (`llm`)
    - evaluation tracking (`evaluation`)
- `preprocessing.yaml`
  - Engine-specific preprocessing profiles.
  - Each stage can be:
    - `true` (always run)
    - `false` (never run)
    - `check` (run based on quality metrics + thresholds)
- `document_classifier.yaml`
  - Rule-based document classifier config.
  - Contains class-specific keyword/regex weights and global threshold.
- `llm_prompts.yaml`
  - Prompt templates used by `src/llm/prompts.py`.
  - Centralized system prompt, classification prompt, extraction template, and referral signature rule.
- `logging.yaml`
  - Python logging `dictConfig` payload.
  - Configures console + rotating file logs.

## Editing Guidelines

- Keep config keys aligned to code access paths in:
  - `src/api/main.py`
  - `src/preprocessing/pipeline.py`
  - `src/classification/document_classifier.py`
  - `src/llm/prompts.py`
  - `src/utils/logger.py`
- Prefer explicit comments for threshold rationale when changing values.
- Validate YAML syntax after edits.

## Common Changes

Most day-to-day config edits fall into a few practical scenarios. The notes below explain not just *what* to change, but *why* you would change it.

### 1) Choosing the default pipeline for local runs

If most of your testing is on extractor heuristics and OCR behavior, set the default to `ocr`.  
If you are iterating on model prompts/LLM behavior, set it to `llm`.

Edit: `ocr.yaml -> api.default_pipeline`

```yaml
api:
  default_pipeline: ocr   # or llm
```

This only controls the default. Requests can still override pipeline per call via query parameter.

### 2) Switching OCR engine under the OCR pipeline

When you stay on the classical OCR path but want different OCR behavior, switch the engine:
- `tesseract` for a straightforward local baseline
- `paddle` when you want PaddleOCR output characteristics

Edit: `ocr.yaml -> ocr.engine`

```yaml
ocr:
  engine: tesseract   # or paddle
```

After switching engines, verify that your preprocessing profile in `preprocessing.yaml` is sensible for that engine.

### 3) Improving PDF readability (small text / faint scans)

If OCR misses text on low-quality PDFs, increase rasterization DPI.  
Higher DPI usually improves recognition quality, but increases memory/latency.

Edit: `ocr.yaml -> ocr.document_loading.pdf_dpi`

```yaml
ocr:
  document_loading:
    pdf_dpi: 300   # common step up from 200
```

Practical pattern: move from `200 -> 300`, test, then only go higher if needed.

### 4) Making preprocessing more or less aggressive

Use `preprocessing.yaml` to decide if stages should always run, never run, or run conditionally:
- `true`: force stage on
- `false`: force stage off
- `check`: run only when quality metrics cross thresholds

Typical use: keep `check` for `deskew`/`contrast`, then tune thresholds if pages are being over-processed.

### 5) Adjusting LLM cost/latency behavior

For the LLM pipeline, most runtime tradeoffs come from model choice and token/page limits:
- `llm.model`
- `llm.max_tokens`
- `llm.max_pages`
- `llm.timeout_seconds`

Lower limits reduce cost/latency; higher limits may improve difficult-document recall.

### 6) Enabling or disabling automatic evaluation tracking

If you want every API request stored in SQLite for later analysis, keep evaluation enabled.  
If you are doing quick dev runs and want fewer writes/log side effects, disable it temporarily.

Edit: `ocr.yaml -> evaluation.enabled`

```yaml
evaluation:
  enabled: true
  db_path: data/evaluation.sqlite3
```

### 7) Increasing/decreasing logging detail

Use `logging.yaml` to tune operational visibility:
- console handler level for terminal noise
- file handler level for deep debugging

For normal local development, `INFO` on console and `DEBUG` in file is a good balance.
