"""SQLite-backed evaluation orchestration for OCR/LLM pipeline outputs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from src.evaluation.db import DEFAULT_DB_PATH, get_connection
from src.evaluation.metrics import compute_run_metrics
from src.evaluation.normalizers import (
    normalize_amount,
    normalize_date,
    normalize_name,
    normalize_text,
)
from src.evaluation.repository import (
    create_run,
    get_document,
    get_run,
    get_run_metrics,
    insert_field_evaluations,
    insert_ocr_artifacts,
    insert_run_metrics,
)


def _coerce_payload(
    payload: Mapping[str, Any] | str | None,
) -> dict[str, Any]:
    """
    Coerce optional payload input into a plain dictionary.

    Args:
        payload (Mapping[str, Any] | str | None): Mapping, JSON string, or `None`.

    Returns:
        dict[str, Any]: Dictionary payload ready for field-level comparison.

    Raises:
        ValueError: If a JSON string cannot be decoded to an object, or if input
            type is unsupported.
    """
    if payload is None:
        return {}
    if isinstance(payload, Mapping):
        return dict(payload)
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON payload must decode to an object.")
        return parsed
    raise ValueError("Payload must be a mapping, JSON string, or None.")


def _resolve_ground_truth_payload(
    *,
    requested_ground_truth: Mapping[str, Any] | str | None,
    document_row: Mapping[str, Any],
) -> dict[str, Any] | None:
    """
    Resolve the effective ground-truth payload for a run.

    Preference order:
    1. Explicit `ground_truth_json` passed to `evaluate_run`.
    2. Stored `documents.ground_truth_json`.
    3. `None` (no field-level evaluation for this run).

    Args:
        requested_ground_truth (Mapping[str, Any] | str | None): Explicit
            run-level ground truth payload.
        document_row (Mapping[str, Any]): Stored `documents` row.

    Returns:
        dict[str, Any] | None: Effective ground-truth payload or `None` when no
            labels are available.

    Raises:
        ValueError: If a resolved JSON payload is malformed.
    """
    if requested_ground_truth is not None:
        return _coerce_payload(requested_ground_truth)

    stored_ground_truth = document_row.get("ground_truth_json")
    if stored_ground_truth is not None:
        return _coerce_payload(stored_ground_truth)

    return None


def _is_present(value: Any) -> bool:
    """
    Determine whether a value should be treated as present.

    Args:
        value (Any): Field value.

    Returns:
        bool: `True` when value is non-empty for evaluation purposes.
    """
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _normalize_by_field(field_name: str, value: Any) -> Any:
    """
    Apply field-aware normalization for normalized-match comparison.

    Args:
        field_name (str): Field key used to select normalization strategy.
        value (Any): Raw field value.

    Returns:
        Any: Normalized scalar/string value, or serialized object/array payload.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    field = field_name.lower()
    if "amount" in field:
        return normalize_amount(value)
    if "date" in field or "time" in field or field.endswith("_dob"):
        return normalize_date(value)
    if "name" in field:
        return normalize_name(value)
    return normalize_text(value)


def _compare_fields(
    ground_truth_json: Mapping[str, Any],
    predicted_json: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """
    Build field-level comparison rows used by both storage and metric scoring.

    Field comparison is key-based over the union of ground-truth and predicted
    fields, which makes missing and hallucinated fields explicit in output.

    Args:
        ground_truth_json (Mapping[str, Any]): Expected field payload.
        predicted_json (Mapping[str, Any]): Predicted field payload.

    Returns:
        list[dict[str, Any]]: Per-field comparison rows with match/missing flags.
    """
    comparisons: list[dict[str, Any]] = []
    all_fields = sorted(set(ground_truth_json) | set(predicted_json))

    for field_name in all_fields:
        expected_value = ground_truth_json.get(field_name)
        predicted_value = predicted_json.get(field_name)

        is_missing = _is_present(expected_value) and not _is_present(predicted_value)
        is_hallucinated = (not _is_present(expected_value)) and _is_present(
            predicted_value
        )
        exact_match = expected_value == predicted_value
        normalized_match = _normalize_by_field(
            field_name,
            expected_value,
        ) == _normalize_by_field(field_name, predicted_value)

        comparisons.append(
            {
                "field_name": field_name,
                "expected_value": expected_value,
                "predicted_value": predicted_value,
                "exact_match": exact_match,
                "normalized_match": normalized_match,
                "is_missing": is_missing,
                "is_hallucinated": is_hallucinated,
            }
        )

    return comparisons


def evaluate_run(
    document_id: int,
    predicted_document_type: str | None,
    predicted_json: Mapping[str, Any] | str | None,
    ground_truth_json: Mapping[str, Any] | str | None,
    raw_response: Mapping[str, Any] | str | None,
    pipeline_name: str,
    model_name: str | None = None,
    ocr_engine: str | None = None,
    latency_ms: float | None = None,
    ocr_artifacts: list[dict[str, Any]] | None = None,
    *,
    connection: sqlite3.Connection | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """
    Persist and score one pipeline run against ground truth.

    Evaluation flow:
    1. Insert one `runs` row.
    2. Compare predicted document type against stored document ground truth.
    3. Compare expected/predicted fields with exact + normalized matching.
    4. Insert field evaluations and aggregate run metrics.
    5. Persist OCR artifacts when provided.

    Args:
        document_id (int): Existing `documents.id` row identifier.
        predicted_document_type (str | None): Pipeline-classified type.
        predicted_json (Mapping[str, Any] | str | None): Predicted structured output.
        ground_truth_json (Mapping[str, Any] | str | None): Ground-truth payload.
        raw_response (Mapping[str, Any] | str | None): Optional unprocessed raw response.
        pipeline_name (str): Pipeline identifier (`ocr` or `llm`).
        model_name (str | None): Model name for LLM runs.
        ocr_engine (str | None): OCR engine name for OCR runs.
        latency_ms (float | None): End-to-end latency in milliseconds.
        ocr_artifacts (list[dict[str, Any]] | None): Optional OCR page artifacts.
        connection (sqlite3.Connection | None): Optional external DB connection.
        db_path (str | Path): SQLite database path if `connection` is omitted.

    Returns:
        dict[str, Any]: Inserted run id and computed metric summary.

    Raises:
        ValueError: If the referenced `document_id` does not exist or payloads
            are malformed.
        sqlite3.Error: If database insertion/query operations fail.
    """
    close_connection = connection is None
    conn = connection or get_connection(db_path, initialize=True)

    try:
        document = get_document(conn, document_id)
        if document is None:
            raise ValueError(f"Document with id={document_id} does not exist.")

        run_id = create_run(
            conn,
            document_id=document_id,
            pipeline_name=pipeline_name,
            model_name=model_name,
            ocr_engine=ocr_engine,
            predicted_document_type=predicted_document_type,
            predicted_json=predicted_json,
            raw_response=raw_response,
            success=True,
            error_message=None,
            latency_ms=latency_ms,
        )

        expected_payload = _resolve_ground_truth_payload(
            requested_ground_truth=ground_truth_json,
            document_row=document,
        )
        predicted_payload = _coerce_payload(predicted_json)

        expected_doc_type = document.get("ground_truth_document_type")
        classification_correct: int | None
        if expected_doc_type is None:
            # No gold document type means "not evaluated", not "incorrect".
            classification_correct = None
        else:
            classification_correct = int(
                normalize_text(expected_doc_type)
                == normalize_text(predicted_document_type)
            )

        field_evaluations = (
            []
            if expected_payload is None
            else _compare_fields(expected_payload, predicted_payload)
        )
        insert_field_evaluations(
            conn,
            run_id=run_id,
            field_evaluations=field_evaluations,
        )

        run_metrics = compute_run_metrics(field_evaluations, classification_correct)
        insert_run_metrics(
            conn,
            run_id=run_id,
            classification_correct=run_metrics["classification_correct"],
            exact_match_score=float(run_metrics["exact_match_score"]),
            normalized_match_score=float(run_metrics["normalized_match_score"]),
            missing_rate=float(run_metrics["missing_rate"]),
            hallucination_rate=float(run_metrics["hallucination_rate"]),
        )

        if ocr_artifacts:
            insert_ocr_artifacts(conn, run_id=run_id, artifacts=ocr_artifacts)

        return {
            "run_id": run_id,
            "classification_correct": run_metrics["classification_correct"],
            "exact_match_score": run_metrics["exact_match_score"],
            "normalized_match_score": run_metrics["normalized_match_score"],
            "missing_rate": run_metrics["missing_rate"],
            "hallucination_rate": run_metrics["hallucination_rate"],
            "field_count": len(field_evaluations),
        }
    finally:
        if close_connection:
            conn.close()


def print_run_summary(
    run_id: int,
    *,
    connection: sqlite3.Connection | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """
    Build and print a concise summary for one stored evaluation run.

    Args:
        run_id (int): Primary key in `runs`.
        connection (sqlite3.Connection | None): Optional external connection.
        db_path (str | Path): Database path when opening an internal connection.

    Returns:
        str: Multi-line summary text.

    Raises:
        ValueError: If the run row or run metrics row does not exist.
        sqlite3.Error: If database queries fail.
    """
    close_connection = connection is None
    conn = connection or get_connection(db_path, initialize=False)

    try:
        run = get_run(conn, run_id)
        if run is None:
            raise ValueError(f"Run with id={run_id} does not exist.")

        metrics = get_run_metrics(conn, run_id)
        if metrics is None:
            raise ValueError(f"Metrics for run id={run_id} do not exist.")

        summary = "\n".join(
            [
                f"Run ID: {run_id}",
                f"Pipeline: {run['pipeline_name']}",
                f"Predicted document type: {run.get('predicted_document_type')}",
                f"Classification correct: {metrics.get('classification_correct')}",
                f"Exact match score: {metrics.get('exact_match_score'):.4f}",
                f"Normalized match score: {metrics.get('normalized_match_score'):.4f}",
                f"Missing rate: {metrics.get('missing_rate'):.4f}",
                f"Hallucination rate: {metrics.get('hallucination_rate'):.4f}",
            ]
        )
        print(summary)
        return summary
    finally:
        if close_connection:
            conn.close()
