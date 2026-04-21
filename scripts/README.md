# Scripts Guide

This folder contains utility scripts for local development and batch execution.

## Files

- `run.sh`
  - Starts FastAPI with Uvicorn reload.
  - Watches both `src/` and `config/` for `.py` and `.yaml` changes.
  - Uses:
    - `HOST` env (default `127.0.0.1`)
    - `PORT` env (default `8000`)
    - `APP_MODULE` env (default `src.api.main:app`)

- `batch_ocr_curl.sh`
  - Batch submits documents to `POST /ocr`.
  - Supports:
    - list file (`--list`)
    - output report path (`--output`)
    - pipeline selection (`--pipeline ocr|llm`)
    - optional evaluation fields (`--gt-doc-type`, `--gt-json`, `--gt-json-file`, `--eval-notes`)
  - Supports per-line ground truth overrides in list files:
    - `path|{"document_type":"receipt","fields":{...}}`
    - `path|@data/ground_truth/receipt.json`

- `paths.txt`
  - Example list file consumed by `batch_ocr_curl.sh`.

## Typical Usage

Start server:

```bash
scripts/run.sh
```

Run batch:

```bash
scripts/batch_ocr_curl.sh \
  --list scripts/paths.txt \
  --pipeline ocr \
  --output logs/ocr_batch_results.txt
```

## Notes

- The batch script sets curl timeouts to unlimited (`--connect-timeout 0`, `--max-time 0`) so long-running local inference does not timeout from curl itself.
- If the server crashes or restarts mid-batch, failed requests are recorded in the output report.
