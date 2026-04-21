# med-ocr

`med-ocr` is a FastAPI service for medical/admin document processing with two parallel processing paths:

1. `ocr` pipeline (classical): preprocessing -> OCR engine -> rule-based classification -> extractor heuristics -> normalization
2. `llm` pipeline (LLM-first): page rendering -> LLM classification -> LLM extraction -> validation -> normalization

The service currently targets:
- `receipt`
- `medical_certificate`
- `referral_letter`
- `unsupported`

## Features

- Single upload endpoint: `POST /ocr`
- Pipeline selection per request: `?pipeline=ocr|llm`
- OCR engine selection via config (`paddle` or `tesseract`)
- Engine-specific preprocessing profiles with `true | false | check`
- OCR span + line reconstruction for extractor-friendly anchors
- Rule-based extractors for supported document types
- LLM extraction with centralized prompt config
- Structured output normalization for stable API payloads
- Optional request-level evaluation persistence to SQLite
- Batch runner script with per-file ground truth support

## Architecture Summary

- API layer (`src/api`): request parsing, dependency wiring, dispatch to selected pipeline, response shaping, evaluation persistence.
- Pipeline layer (`src/api/pipeline`): shared contract plus concrete OCR/LLM orchestration classes.
- OCR layer (`src/ocr`): engine adapters, shared result dataclasses, line reconstruction.
- Classification + extraction (`src/classification`, `src/extraction`): rule-based document typing and document-specific field extraction.
- LLM layer (`src/llm`): provider abstraction, LiteLLM client, prompt builders, schema validation.
- Normalization (`src/normalisation`): maps raw fields to final response schema.
- Evaluation (`src/evaluation`): SQLite schema/repository/evaluator/metrics.
- Utilities (`src/utils`): YAML loading, logging, image conversion, document loading.

## Repository Tree

```text
med-ocr/
├── config/                     # YAML runtime configuration
├── data/                       # sample documents, ground truth, evaluation DB
├── logs/                       # runtime logs + batch output files
├── notebooks/                  # exploratory notebooks (optional)
├── scripts/                    # run and batch utilities
├── src/
│   ├── api/                    # FastAPI app + route + pipeline dispatcher
│   ├── classification/         # rule-based document classifier
│   ├── evaluation/             # SQLite-backed evaluation subsystem
│   ├── extraction/             # document extractors + helper modules
│   ├── llm/                    # LLM client, prompts, schemas, validation
│   ├── normalisation/          # final output normalization
│   ├── ocr/                    # OCR result schemas + engine adapters
│   ├── preprocessing/          # preprocessing stages + profile builder
│   └── utils/                  # shared helpers
└── tests/                      # pytest suite
```

## Installation

### Prerequisites

- Python `3.13+` (see `.python-version`)
- One of:
  - `uv` (recommended, repo uses `uv.lock`)
  - `pip` + virtualenv

System tools likely needed in local environments:
- Tesseract binary (for `pytesseract` runtime path)
- Poppler (for PDF rasterization used by `pdf2image`)

### Environment Setup

Using `uv`:

```bash
uv sync
source .venv/bin/activate
```

Using `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Environment Variables

Create `.env` with at least:

```bash
OPENAI_API_KEY=your_key_here
```

`OPENAI_API_KEY` is used by the LLM pipeline (`src/llm/litellm_client.py`) when `llm.client=litellm`.

## Running Locally

### Start API

```bash
scripts/run.sh
```

The script runs:
- `uvicorn src.api.main:app`
- `--reload`
- watches both `src/` and `config/` (`*.py` and `*.yaml`)

### Manual Request

OCR pipeline:

```bash
curl -X POST "http://127.0.0.1:8000/ocr?pipeline=ocr" \
  -H "accept: application/json" \
  -F "file=@/absolute/path/document.pdf;type=application/pdf"
```

LLM pipeline:

```bash
curl -X POST "http://127.0.0.1:8000/ocr?pipeline=llm" \
  -H "accept: application/json" \
  -F "file=@/absolute/path/document.pdf;type=application/pdf"
```

If `pipeline` query arg is omitted, default comes from `config/ocr.yaml -> api.default_pipeline`.

## API Usage

### Endpoint

- `POST /ocr`
- multipart form upload

### Request Inputs

Required:
- `file` (`UploadFile`)
  - Supported by current loader:
    - `application/pdf`
    - `image/png`
    - `image/jpeg` / `image/jpg`

Optional:
- query: `pipeline=ocr|llm`
- form: `ground_truth_document_type`
- form: `ground_truth_json`
- form: `evaluation_notes`

`ground_truth_json` supports two shapes:

1. Flat fields object:
```json
{
  "claimant_name": "JOHN DOE",
  "total_amount": 49.25
}
```

2. Wrapped object:
```json
{
  "document_type": "receipt",
  "fields": {
    "claimant_name": "JOHN DOE",
    "total_amount": 49.25
  }
}
```

### Response Shape

```json
{
  "message": "Processing completed.",
  "result": {
    "document_type": "receipt",
    "total_time": 2.34,
    "evaluation_run_id": 12,
    "stage_timings": {
      "document_loading": 0.21,
      "quality_check": 0.01
    },
    "finalJson": {}
  }
}
```

## Batch Inference

Use:

```bash
scripts/batch_ocr_curl.sh \
  --list scripts/paths.txt \
  --pipeline ocr \
  --output logs/ocr_batch_results.txt
```

`scripts/paths.txt` supports per-line ground truth:

```text
data/pdf/receipt.pdf|@data/ground_truth/receipt.json
data/pdf/medical_certificate.pdf|@data/ground_truth/medical_certificate.json
data/pdf/referral_letter.pdf|@data/ground_truth/referral_letter.json
```

## Configuration

Key files:

- `config/ocr.yaml`
  - default API pipeline
  - OCR engine selection + engine kwargs
  - LLM client/model settings
  - evaluation DB enable/path
- `config/preprocessing.yaml`
  - per-engine preprocessing stage mode
  - quality thresholds for `check` mode
- `config/document_classifier.yaml`
  - scoring rules and threshold for rule-based classifier
- `config/llm_prompts.yaml`
  - centralized system/classification/extraction prompt templates
- `config/logging.yaml`
  - console + rotating-file logging setup

## Evaluation (SQLite)

When `evaluation.enabled: true` in `config/ocr.yaml`, every API request is persisted in SQLite (`evaluation.db_path`).

Core tables:
- `documents`
- `runs`
- `ocr_artifacts`
- `field_evaluations`
- `run_metrics`

Stored payloads are JSON-as-TEXT for inspectability/debugging.

### Quick DB Inspection

```bash
sqlite3 data/evaluation.sqlite3 ".tables"
sqlite3 data/evaluation.sqlite3 "SELECT id, pipeline_name, predicted_document_type, created_at FROM runs ORDER BY id DESC LIMIT 20;"
```

## Development Notes

Current tradeoffs/limitations:
- OCR extractors are heuristic and document-layout sensitive; to improve robustness, these extractors will have to be fine-tuned in accordance to more available data.
- Referral handwritten-signature detection is conservative by design (prefers false negatives over false positives).
- OCR and LLM paths share normalization but do not share classification/extraction internals.
