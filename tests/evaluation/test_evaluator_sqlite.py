"""Unit tests for SQLite-backed evaluation orchestration."""

from __future__ import annotations

from src.evaluation.db import get_connection
from src.evaluation.evaluator import evaluate_run, print_run_summary
from src.evaluation.repository import create_document


def test_evaluate_run_persists_rows_and_metrics(tmp_path) -> None:
    """`evaluate_run` should persist run, field rows, OCR artifacts, and metrics."""
    db_path = tmp_path / "evaluation.sqlite3"
    connection = get_connection(db_path, initialize=True)

    document_id = create_document(
        connection,
        filename="receipt.pdf",
        ground_truth_document_type="receipt",
        ground_truth_json={
            "claimant_name": "John Doe",
            "tax_amount": 3.65,
            "total_amount": "49.28",
        },
    )

    result = evaluate_run(
        document_id=document_id,
        predicted_document_type="receipt",
        predicted_json={
            "claimant_name": "john   doe",
            "tax_amount": "S$ 3.65",
            "total_amount": "49.28",
        },
        ground_truth_json={
            "claimant_name": "John Doe",
            "tax_amount": 3.65,
            "total_amount": "49.28",
        },
        raw_response={"source": "unit-test"},
        pipeline_name="ocr",
        ocr_engine="paddle",
        latency_ms=120.5,
        ocr_artifacts=[
            {
                "page_number": 1,
                "full_text": "TOTAL AMOUNT PAID 49.28",
                "lines": [
                    {
                        "text": "TOTAL AMOUNT PAID 49.28",
                        "spans": [{"text": "TOTAL"}, {"text": "49.28"}],
                    }
                ],
                "average_confidence": 0.98,
            }
        ],
        connection=connection,
    )

    assert result["classification_correct"] == 1
    assert result["field_count"] == 3
    assert result["exact_match_score"] == 1 / 3
    assert result["normalized_match_score"] == 1.0
    assert result["missing_rate"] == 0.0
    assert result["hallucination_rate"] == 0.0

    run_count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    field_eval_count = connection.execute(
        "SELECT COUNT(*) FROM field_evaluations"
    ).fetchone()[0]
    artifact_count = connection.execute("SELECT COUNT(*) FROM ocr_artifacts").fetchone()[
        0
    ]
    metric_count = connection.execute("SELECT COUNT(*) FROM run_metrics").fetchone()[0]

    assert run_count == 1
    assert field_eval_count == 3
    assert artifact_count == 1
    assert metric_count == 1

    summary = print_run_summary(result["run_id"], connection=connection)
    assert "Run ID:" in summary
    assert "Pipeline: ocr" in summary

    connection.close()


def test_evaluate_run_supports_missing_ground_truth_document_type(tmp_path) -> None:
    """Classification metric should be nullable when document type label is missing."""
    db_path = tmp_path / "evaluation.sqlite3"
    connection = get_connection(db_path, initialize=True)

    document_id = create_document(connection, filename="unknown.pdf")
    result = evaluate_run(
        document_id=document_id,
        predicted_document_type="receipt",
        predicted_json={"provider_name": "Clinic A"},
        ground_truth_json={},
        raw_response={"source": "unit-test"},
        pipeline_name="llm",
        model_name="gpt-5.4-mini",
        connection=connection,
    )

    assert result["classification_correct"] is None

    db_value = connection.execute(
        "SELECT classification_correct FROM run_metrics WHERE run_id = ?",
        (result["run_id"],),
    ).fetchone()[0]
    assert db_value is None

    connection.close()


def test_evaluate_run_skips_field_scoring_when_ground_truth_absent(tmp_path) -> None:
    """Runs without any ground-truth payload should persist with zero field metrics."""
    db_path = tmp_path / "evaluation.sqlite3"
    connection = get_connection(db_path, initialize=True)

    document_id = create_document(connection, filename="unlabeled.pdf")
    result = evaluate_run(
        document_id=document_id,
        predicted_document_type="medical_certificate",
        predicted_json={"claimant_name": "JOHN DOE", "provider_name": "Clinic A"},
        ground_truth_json=None,
        raw_response={"source": "unit-test"},
        pipeline_name="ocr",
        connection=connection,
    )

    assert result["field_count"] == 0
    assert result["exact_match_score"] == 0.0
    assert result["normalized_match_score"] == 0.0
    assert result["missing_rate"] == 0.0
    assert result["hallucination_rate"] == 0.0

    field_eval_count = connection.execute(
        "SELECT COUNT(*) FROM field_evaluations WHERE run_id = ?",
        (result["run_id"],),
    ).fetchone()[0]
    assert field_eval_count == 0

    connection.close()
