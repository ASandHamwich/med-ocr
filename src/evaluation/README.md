# Evaluation Subsystem

This package provides lightweight evaluation utilities plus SQLite persistence for request-level tracking.

## Files

- `schema.sql`
  - SQLite schema for:
    - `documents`
    - `runs`
    - `ocr_artifacts`
    - `field_evaluations`
    - `run_metrics`
- `db.py`
  - Connection and schema initialization helpers.
- `repository.py`
  - CRUD-style insert/fetch functions for each table.
- `normalizers.py`
  - Evaluation-oriented normalization (text/name/amount/date).
- `metrics.py`
  - Aggregate metric calculations and in-memory case evaluator.
- `evaluator.py`
  - `evaluate_run(...)` orchestration:
    - insert run
    - compare fields
    - compute metrics
    - persist artifacts
  - `print_run_summary(...)`
- `schemas.py`
  - `EvaluationCase` dataclass for in-memory metric utilities.

## Runtime Integration

- API startup initializes DB when evaluation is enabled (`src/api/main.py`).
- `POST /ocr` optionally persists each request via `evaluate_run(...)`.

## Metric Definitions

Metrics are computed in two layers:

1. **Field-level comparison rows** (`field_evaluations`)
2. **Run-level aggregates** (`run_metrics`)

The evaluator first builds one comparison row per field name in the **union** of:
- expected (ground truth) keys
- predicted keys

This is important because it captures not only incorrect values, but also:
- missing expected fields
- extra hallucinated fields

### Field-level flags

For each field:

- `exact_match`
  - `1` when `expected_value == predicted_value` exactly.
  - Sensitive to formatting/type differences.
- `normalized_match`
  - `1` when values match after field-aware normalization.
  - Uses `normalizers.py`:
    - amount-like fields -> amount normalization
    - date/time-like fields -> date normalization
    - name-like fields -> name normalization
    - otherwise -> text normalization
- `is_missing`
  - `1` when expected has a value but predicted is empty/null.
- `is_hallucinated`
  - `1` when expected is empty/null but predicted has a value.

### Run-level metrics

`run_metrics` is computed from all field-evaluation rows for that run:

- `classification_correct`
  - `1` when predicted document type matches ground-truth document type.
  - `0` when both are present but different.
  - `NULL` when no ground-truth document type is available.
- `exact_match_score`
  - `exact_match_count / total_fields_compared`
- `normalized_match_score`
  - `normalized_match_count / total_fields_compared`
- `missing_rate`
  - `missing_count / total_fields_compared`
- `hallucination_rate`
  - `hallucinated_count / total_fields_compared`

Interpretation:
- High `normalized_match_score` with lower `exact_match_score` usually means extraction is semantically right but formatting/type cleanup differs.
- High `missing_rate` indicates under-extraction.
- High `hallucination_rate` indicates over-extraction or poor field constraints.

## How To Inspect Metrics

You can inspect metrics from either:
- SQLite CLI (fast operational checks), or
- Python helper (`print_run_summary`) for quick run reports.

### 1) Quick SQLite checks

List tables:

```bash
sqlite3 data/evaluation.sqlite3 ".tables"
```

Recent runs:

```bash
sqlite3 data/evaluation.sqlite3 "
SELECT id, pipeline_name, predicted_document_type, success, latency_ms, created_at
FROM runs
ORDER BY id DESC
LIMIT 20;
"
```

Recent aggregate metrics:

```bash
sqlite3 data/evaluation.sqlite3 "
SELECT rm.run_id,
       rm.classification_correct,
       rm.exact_match_score,
       rm.normalized_match_score,
       rm.missing_rate,
       rm.hallucination_rate
FROM run_metrics rm
ORDER BY rm.run_id DESC
LIMIT 20;
"
```

### 2) Drill into one run

Get field-by-field diagnostics for a run (replace `42`):

```bash
sqlite3 data/evaluation.sqlite3 "
SELECT field_name,
       expected_value,
       predicted_value,
       exact_match,
       normalized_match,
       is_missing,
       is_hallucinated
FROM field_evaluations
WHERE run_id = 42
ORDER BY field_name;
"
```

This is the most useful query for debugging why a run scored poorly.

### 3) Compare pipelines over time

Pipeline-level trend snapshot:

```bash
sqlite3 data/evaluation.sqlite3 "
SELECT r.pipeline_name,
       COUNT(*) AS runs,
       AVG(rm.classification_correct) AS cls_acc,
       AVG(rm.exact_match_score) AS exact_avg,
       AVG(rm.normalized_match_score) AS norm_avg,
       AVG(rm.missing_rate) AS missing_avg,
       AVG(rm.hallucination_rate) AS halluc_avg
FROM runs r
JOIN run_metrics rm ON rm.run_id = r.id
GROUP BY r.pipeline_name;
"
```

Use this to compare `ocr` vs `llm` behavior at a coarse level.

### 4) Python summary helper

For a concise printable summary:

```python
from src.evaluation import print_run_summary

print_run_summary(42)
```

This reads `runs` and `run_metrics`, then prints:
- classification correctness
- exact/normalized match scores
- missing/hallucination rates

### 5) Practical review workflow

A reliable debugging sequence is:

1. Check recent runs (`runs`) for latency, pipeline, and predicted type.
2. Check `run_metrics` to find weak runs (low normalized score / high missing or hallucination).
3. Inspect `field_evaluations` for the weak run to identify which fields failed and why.
4. If OCR pipeline, inspect `ocr_artifacts` (`full_text`, `lines_json`) to see whether failure came from OCR quality or extraction logic.
5. Apply extractor/classifier/prompt/config fixes and compare new runs against previous metrics.

## Design Choice

JSON payloads are stored as TEXT (not binary) for inspectability in SQLite tooling.
