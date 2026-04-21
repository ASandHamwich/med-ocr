"""Metric computation helpers for extraction-output evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from src.evaluation.schemas import EvaluationCase


def compute_field_metrics(field_evals: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """
    Compute aggregate field-level metrics for one evaluation run.

    Metric definitions:
    - `exact_match_score`: fraction of fields with exact string/value equality.
    - `normalized_match_score`: fraction of fields that match after normalization.
    - `missing_rate`: fraction of expected fields left empty by prediction.
    - `hallucination_rate`: fraction of fields where prediction produced a value
      while ground truth is empty.

    Args:
        field_evals (Sequence[Mapping[str, Any]]): Field comparison rows.

    Returns:
        dict[str, float]: Aggregate metric values in `[0.0, 1.0]`.
    """
    total = len(field_evals)
    if total == 0:
        return {
            "exact_match_score": 0.0,
            "normalized_match_score": 0.0,
            "missing_rate": 0.0,
            "hallucination_rate": 0.0,
        }

    exact = 0
    normalized = 0
    missing = 0
    hallucinated = 0

    for row in field_evals:
        exact += int(bool(row.get("exact_match", False)))
        normalized += int(bool(row.get("normalized_match", False)))
        missing += int(bool(row.get("is_missing", False)))
        hallucinated += int(bool(row.get("is_hallucinated", False)))

    return {
        "exact_match_score": exact / total,
        "normalized_match_score": normalized / total,
        "missing_rate": missing / total,
        "hallucination_rate": hallucinated / total,
    }


def compute_run_metrics(
    field_evals: Sequence[Mapping[str, Any]],
    classification_correct: bool | int | None,
) -> dict[str, float | int | None]:
    """
    Compute run-level metrics by combining classification and field-level scores.

    Args:
        field_evals (Sequence[Mapping[str, Any]]): Field comparison rows.
        classification_correct (bool | int | None): Whether document-type
            classification matches ground truth. `None` means unavailable.

    Returns:
        dict[str, float | int | None]: Metrics payload ready for persistence.
    """
    aggregate = compute_field_metrics(field_evals)
    return {
        "classification_correct": (
            None if classification_correct is None else int(bool(classification_correct))
        ),
        "exact_match_score": aggregate["exact_match_score"],
        "normalized_match_score": aggregate["normalized_match_score"],
        "missing_rate": aggregate["missing_rate"],
        "hallucination_rate": aggregate["hallucination_rate"],
    }


def evaluate_cases(cases: Sequence[EvaluationCase]) -> dict[str, Any]:
    """
    Compute document-level and field-level exact-match metrics.

    The evaluator is intentionally simple and deterministic for technical
    assessment workflows:
    - document-level exact match requires all expected keys to match.
    - field-level score is computed per key across samples where the key exists
      in expected payloads.

    Args:
        cases (Sequence[EvaluationCase]): Evaluation cases to score.

    Returns:
        dict[str, Any]: Summary metrics including aggregate and per-document stats.
    """
    if not cases:
        return {
            "total_cases": 0,
            "document_exact_match_rate": 0.0,
            "by_document_type": {},
        }

    total_exact_matches = 0
    by_document_type: dict[str, dict[str, Any]] = {}

    grouped: dict[str, list[EvaluationCase]] = defaultdict(list)
    for case in cases:
        grouped[case.document_type].append(case)

    for document_type, doc_cases in grouped.items():
        summary = _evaluate_document_group(doc_cases)
        by_document_type[document_type] = summary
        total_exact_matches += summary["document_exact_match_count"]

    total_cases = len(cases)
    return {
        "total_cases": total_cases,
        "document_exact_match_rate": total_exact_matches / total_cases,
        "by_document_type": by_document_type,
    }


def _evaluate_document_group(cases: Sequence[EvaluationCase]) -> dict[str, Any]:
    """
    Evaluate one document-type group.

    Args:
        cases (Sequence[EvaluationCase]): Cases that share a document type.

    Returns:
        dict[str, Any]: Exact-match summary and per-field accuracies.
    """
    field_correct: dict[str, int] = defaultdict(int)
    field_total: dict[str, int] = defaultdict(int)
    exact_match_count = 0

    for case in cases:
        expected_keys = set(case.expected.keys())
        is_exact_match = True

        for key in expected_keys:
            field_total[key] += 1
            if _values_equal(case.expected.get(key), case.predicted.get(key)):
                field_correct[key] += 1
            else:
                is_exact_match = False

        if is_exact_match:
            exact_match_count += 1

    field_accuracy = {
        key: field_correct[key] / field_total[key]
        for key in sorted(field_total)
    }

    return {
        "cases": len(cases),
        "document_exact_match_count": exact_match_count,
        "document_exact_match_rate": exact_match_count / len(cases),
        "field_accuracy": field_accuracy,
    }


def _values_equal(expected: Any, predicted: Any) -> bool:
    """
    Compare expected and predicted values with lightweight normalization.

    Args:
        expected (Any): Gold value.
        predicted (Any): Predicted value.

    Returns:
        bool: `True` when values are equivalent for exact-match scoring.
    """
    return _normalize_value(expected) == _normalize_value(predicted)


def _normalize_value(value: Any) -> Any:
    """
    Normalize scalar values for stable comparison.

    String normalization avoids mismatches from whitespace or casing noise that
    does not change semantic meaning for these structured fields.

    Args:
        value (Any): Input value.

    Returns:
        Any: Normalized comparison-ready value.
    """
    if isinstance(value, str):
        return " ".join(value.lower().split())
    return value
