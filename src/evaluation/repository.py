"""Repository helpers for persisting and retrieving evaluation records."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any, Mapping, Sequence


def _utc_now() -> str:
    """
    Return the current UTC timestamp in ISO-8601 format.

    Returns:
        str: Timestamp suitable for `created_at` TEXT columns.
    """
    return datetime.now(UTC).isoformat()


def _serialize_json(value: Any) -> str | None:
    """
    Serialize JSON-like values for storage in TEXT columns.

    Strings are stored as-is so already-serialized payloads remain readable.

    Args:
        value (Any): Value to serialize.

    Returns:
        str | None: JSON string representation, original string, or `None`.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def create_document(
    connection: sqlite3.Connection,
    *,
    filename: str,
    ground_truth_document_type: str | None = None,
    ground_truth_json: Mapping[str, Any] | str | None = None,
    notes: str | None = None,
    created_at: str | None = None,
) -> int:
    """
    Insert one source document row.

    Documents represent static inputs and optional gold labels. Each processing
    attempt is tracked separately in `runs`, allowing multiple OCR/LLM runs per
    document while keeping shared metadata in one place.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        filename (str): Source filename for the uploaded document.
        ground_truth_document_type (str | None): Optional gold document label.
        ground_truth_json (Mapping[str, Any] | str | None): Optional gold payload.
        notes (str | None): Optional reviewer notes.
        created_at (str | None): Optional override timestamp.

    Returns:
        int: Newly inserted `documents.id`.

    Raises:
        sqlite3.Error: If insertion fails.
    """
    cursor = connection.execute(
        """
        INSERT INTO documents (
            filename,
            ground_truth_document_type,
            ground_truth_json,
            notes,
            created_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            filename,
            ground_truth_document_type,
            _serialize_json(ground_truth_json),
            notes,
            created_at or _utc_now(),
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def create_run(
    connection: sqlite3.Connection,
    *,
    document_id: int,
    pipeline_name: str,
    model_name: str | None = None,
    ocr_engine: str | None = None,
    predicted_document_type: str | None = None,
    predicted_json: Mapping[str, Any] | str | None = None,
    raw_response: Mapping[str, Any] | str | None = None,
    success: bool | int = True,
    error_message: str | None = None,
    latency_ms: float | None = None,
    created_at: str | None = None,
) -> int:
    """
    Insert one pipeline run row for a document.

    `runs` stores per-execution outputs and diagnostics (pipeline/model/latency)
    so evaluator results can be compared across OCR and LLM paths.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        document_id (int): Foreign key to `documents.id`.
        pipeline_name (str): Processing path name (`ocr` or `llm`).
        model_name (str | None): Optional model identifier for LLM runs.
        ocr_engine (str | None): Optional OCR engine identifier.
        predicted_document_type (str | None): Predicted document class.
        predicted_json (Mapping[str, Any] | str | None): Final structured prediction.
        raw_response (Mapping[str, Any] | str | None): Optional raw payload.
        success (bool | int): Run success flag.
        error_message (str | None): Optional error detail.
        latency_ms (float | None): Optional runtime latency in milliseconds.
        created_at (str | None): Optional override timestamp.

    Returns:
        int: Newly inserted `runs.id`.

    Raises:
        sqlite3.Error: If insertion fails.
    """
    cursor = connection.execute(
        """
        INSERT INTO runs (
            document_id,
            pipeline_name,
            model_name,
            ocr_engine,
            predicted_document_type,
            predicted_json,
            raw_response,
            success,
            error_message,
            latency_ms,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            pipeline_name,
            model_name,
            ocr_engine,
            predicted_document_type,
            _serialize_json(predicted_json),
            _serialize_json(raw_response),
            int(bool(success)),
            error_message,
            latency_ms,
            created_at or _utc_now(),
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def insert_ocr_artifacts(
    connection: sqlite3.Connection,
    *,
    run_id: int,
    artifacts: Sequence[Mapping[str, Any]],
) -> None:
    """
    Insert OCR page artifacts for one run.

    The artifacts are intentionally stored page-by-page so reviewers can inspect
    OCR text and reconstructed lines alongside run metrics.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        run_id (int): Foreign key to `runs.id`.
        artifacts (Sequence[Mapping[str, Any]]): OCR page artifact payloads.

    Returns:
        None: Inserts are committed in-place.

    Raises:
        sqlite3.Error: If insertion fails.
    """
    if not artifacts:
        return

    rows = [
        (
            run_id,
            artifact.get("page_number"),
            artifact.get("full_text"),
            _serialize_json(artifact.get("lines", [])),
            artifact.get("average_confidence"),
        )
        for artifact in artifacts
    ]

    connection.executemany(
        """
        INSERT INTO ocr_artifacts (
            run_id,
            page_number,
            full_text,
            lines_json,
            average_confidence
        ) VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )
    connection.commit()


def insert_field_evaluations(
    connection: sqlite3.Connection,
    *,
    run_id: int,
    field_evaluations: Sequence[Mapping[str, Any]],
) -> None:
    """
    Insert field-by-field comparison rows for one run.

    This separation makes it easy to trace which exact fields failed even when
    aggregate run metrics look acceptable.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        run_id (int): Foreign key to `runs.id`.
        field_evaluations (Sequence[Mapping[str, Any]]): Field comparison rows.

    Returns:
        None: Inserts are committed in-place.

    Raises:
        sqlite3.Error: If insertion fails.
    """
    if not field_evaluations:
        return

    rows = [
        (
            run_id,
            evaluation["field_name"],
            _serialize_json(evaluation.get("expected_value")),
            _serialize_json(evaluation.get("predicted_value")),
            int(bool(evaluation.get("exact_match", False))),
            int(bool(evaluation.get("normalized_match", False))),
            int(bool(evaluation.get("is_missing", False))),
            int(bool(evaluation.get("is_hallucinated", False))),
        )
        for evaluation in field_evaluations
    ]

    connection.executemany(
        """
        INSERT INTO field_evaluations (
            run_id,
            field_name,
            expected_value,
            predicted_value,
            exact_match,
            normalized_match,
            is_missing,
            is_hallucinated
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    connection.commit()


def insert_run_metrics(
    connection: sqlite3.Connection,
    *,
    run_id: int,
    classification_correct: bool | int | None,
    exact_match_score: float,
    normalized_match_score: float,
    missing_rate: float,
    hallucination_rate: float,
) -> int:
    """
    Insert aggregate run metrics.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        run_id (int): Foreign key to `runs.id`.
        classification_correct (bool | int | None): Classification correctness flag.
        exact_match_score (float): Exact match ratio across evaluated fields.
        normalized_match_score (float): Normalized match ratio across fields.
        missing_rate (float): Fraction of fields marked missing.
        hallucination_rate (float): Fraction of fields marked hallucinated.

    Returns:
        int: Newly inserted `run_metrics.id`.

    Raises:
        sqlite3.Error: If insertion fails.
    """
    cursor = connection.execute(
        """
        INSERT INTO run_metrics (
            run_id,
            classification_correct,
            exact_match_score,
            normalized_match_score,
            missing_rate,
            hallucination_rate
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            (
                None
                if classification_correct is None
                else int(bool(classification_correct))
            ),
            exact_match_score,
            normalized_match_score,
            missing_rate,
            hallucination_rate,
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def get_run(connection: sqlite3.Connection, run_id: int) -> dict[str, Any] | None:
    """
    Fetch one run row as a dictionary.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        run_id (int): Primary key in `runs`.

    Returns:
        dict[str, Any] | None: Run row when found, otherwise `None`.
    """
    row = connection.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    return dict(row)


def get_document(
    connection: sqlite3.Connection,
    document_id: int,
) -> dict[str, Any] | None:
    """
    Fetch one document row as a dictionary.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        document_id (int): Primary key in `documents`.

    Returns:
        dict[str, Any] | None: Document row when found, otherwise `None`.
    """
    row = connection.execute(
        "SELECT * FROM documents WHERE id = ?",
        (document_id,),
    ).fetchone()
    if row is None:
        return None
    return dict(row)


def get_run_metrics(
    connection: sqlite3.Connection,
    run_id: int,
) -> dict[str, Any] | None:
    """
    Fetch aggregate metrics for one run.

    Args:
        connection (sqlite3.Connection): Open SQLite connection.
        run_id (int): Foreign key to `runs.id`.

    Returns:
        dict[str, Any] | None: Metric row when found, otherwise `None`.
    """
    row = connection.execute(
        "SELECT * FROM run_metrics WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    return dict(row)
