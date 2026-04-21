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

## Setup and Run (Detailed Walkthrough)

If you are setting up this repository for the first time, use this sequence. The flow is designed so you can validate each layer incrementally before debugging pipeline logic.

### 1) Prerequisites

You need Python `3.13+` (see `.python-version`). The project is dependency-managed with `uv`, and a committed `uv.lock` is present, so `uv` is the recommended path for deterministic installs.

For OCR-specific runtime support, install system dependencies:
- Tesseract binary (required when `ocr.engine=tesseract`)
- Poppler tools (required by `pdf2image` to rasterize PDFs)

### 2) Create environment and install dependencies

Recommended (`uv`):

```bash
uv sync
source .venv/bin/activate
```

At this stage, a good sanity check is:

```bash
uv run pytest -q
```

If tests pass, your Python/runtime dependency layer is healthy.

### 3) Configure environment variables

Create a local `.env` file. At minimum, set:

```bash
OPENAI_API_KEY=your_key_here
```

This key is read by `src/llm/litellm_client.py` through the environment variable named in `config/ocr.yaml -> llm.api_key_env`.

If you are only testing the OCR pipeline (`?pipeline=ocr`), the key is not required for request execution, but keeping `.env` ready avoids future friction when switching to the LLM path.

### 4) Confirm configuration intent before boot

Before starting the server, quickly verify:
- `config/ocr.yaml -> api.default_pipeline`
- `config/ocr.yaml -> ocr.engine`
- `config/ocr.yaml -> evaluation.enabled`

This prevents confusion where a request appears to run “the wrong pipeline” because the default pipeline in config was changed previously.

### 5) Start the API

Run:

```bash
scripts/run.sh
```

The script launches Uvicorn with reload and watches both:
- source code (`src/**/*.py`)
- configuration (`config/**/*.yaml`)

So changes to pipeline logic and config values both trigger reload in local development.

### 6) Send a verification request

OCR path:

```bash
curl -X POST "http://127.0.0.1:8000/ocr?pipeline=ocr" \
  -H "accept: application/json" \
  -F "file=@/absolute/path/document.pdf;type=application/pdf"
```

LLM path:

```bash
curl -X POST "http://127.0.0.1:8000/ocr?pipeline=llm" \
  -H "accept: application/json" \
  -F "file=@/absolute/path/document.pdf;type=application/pdf"
```

If `pipeline` is omitted, the route uses `config/ocr.yaml -> api.default_pipeline`.

### 7) Inspect outputs and logs

For each request, inspect:
- API response:
  - `result.document_type`
  - `result.finalJson`
  - `result.stage_timings`
  - `result.evaluation_run_id` (if evaluation enabled)
- Logs in `logs/app.log` for stage-level traces
- SQLite rows in `data/evaluation.sqlite3` for persisted evaluation diagnostics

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

## Extending to New Document Types

Adding a new document type cleanly means updating both the decision layer (classification) and the field-shaping layer (extraction + normalization). The safest way is to add it end-to-end in small, verifiable steps rather than editing everything at once.

### Architectural principle

In this codebase, a “document type” is a contract that must stay consistent across:
1. classification label
2. extraction logic
3. normalized output schema
4. tests and (optionally) evaluation ground truth

If one of these is missing, requests may classify correctly but fail during extraction or normalization.

### Step-by-step extension path

### 1) Define the target schema first

Start by writing the final normalized fields you want to return for the new type. This prevents drift where OCR and LLM paths produce incompatible shapes.

Then update:
- `src/normalisation/builder.py`
  - add `build_<new_type>_response(...)`
  - add dispatch case in `build_final_json(...)`
- `src/normalisation/helper.py` if new field normalizers are needed

This gives you a stable output target early.

### 2) Add classification support

For the OCR pipeline classifier:
- update `config/document_classifier.yaml`
  - add a new class block under `classes`
  - provide keyword/regex scoring rules
  - tune weights relative to existing classes

If needed, add targeted heuristics in:
- `src/classification/document_classifier.py`

Goal at this stage: the classifier can assign the new label with stable threshold behavior.

### 3) Implement OCR extractor

Create extractor implementation:
- add class in `src/extraction/extractors/` (usually one file per type)
- implement `extract(...) -> RawExtraction`
- use helper modules in `src/extraction/helpers/` for geometry/span parsing

Register it:
- `src/extraction/registry.py`

Goal at this stage: OCR pipeline can classify new type and return raw fields.

### 4) Wire LLM schema and prompt behaviour

For the LLM path, update:
- `src/llm/schemas.py`
  - extend `DocumentType`
  - add field list in `EXTRACTION_FIELDS`
  - add alias mapping in `_DOCUMENT_TYPE_ALIASES` if needed
- `config/llm_prompts.yaml`
  - extend classification guidance
  - ensure extraction instructions for new type are explicit and conservative
- `src/llm/prompts.py`
  - adjust builder logic only if the current generic template is insufficient

Goal: LLM pipeline can classify and emit field keys for the new type.

### 5) Keep API contract and error behavior unchanged

Do not alter success envelope or standardized error response contract while adding a type. Keep changes scoped to type-specific classification/extraction/normalization logic.


### 6) Validate in both pipelines

Run comparative checks:
- `POST /ocr?pipeline=ocr`
- `POST /ocr?pipeline=llm`

Confirm:
- same document type label
- normalized schema keys match expected contract
- no regressions in existing document types

### Common pitfalls when adding a type

- Classifier label mismatch vs extractor registry key (string mismatch).
- Normalization builder missing dispatch branch.
- LLM schema updated but prompt instructions still biased to old types.
- Ground truth shape differs from expected wrapped format (`document_type` + `fields`).
- Overly permissive classifier weights causing false positives on existing types.
