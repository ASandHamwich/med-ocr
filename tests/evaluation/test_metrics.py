"""Unit tests for evaluation metric helpers."""

from __future__ import annotations

from src.evaluation import EvaluationCase, evaluate_cases


def test_evaluate_cases_returns_empty_summary_for_no_cases() -> None:
    summary = evaluate_cases([])

    assert summary == {
        "total_cases": 0,
        "document_exact_match_rate": 0.0,
        "by_document_type": {},
    }


def test_evaluate_cases_computes_exact_and_field_rates() -> None:
    cases = [
        EvaluationCase(
            document_type="receipt",
            expected={"claimant_name": "John Doe", "tax_amount": 365},
            predicted={"claimant_name": "john   doe", "tax_amount": 365},
        ),
        EvaluationCase(
            document_type="receipt",
            expected={"claimant_name": "Mary Tan", "tax_amount": 120},
            predicted={"claimant_name": "mary tan", "tax_amount": 999},
        ),
        EvaluationCase(
            document_type="referral_letter",
            expected={"claimant_name": "John Doe", "signature_presence": False},
            predicted={"claimant_name": "JOHN DOE", "signature_presence": False},
        ),
    ]

    summary = evaluate_cases(cases)

    assert summary["total_cases"] == 3
    assert summary["document_exact_match_rate"] == 2 / 3

    receipt = summary["by_document_type"]["receipt"]
    assert receipt["cases"] == 2
    assert receipt["document_exact_match_count"] == 1
    assert receipt["document_exact_match_rate"] == 0.5
    assert receipt["field_accuracy"]["claimant_name"] == 1.0
    assert receipt["field_accuracy"]["tax_amount"] == 0.5

    referral = summary["by_document_type"]["referral_letter"]
    assert referral["cases"] == 1
    assert referral["document_exact_match_count"] == 1
    assert referral["document_exact_match_rate"] == 1.0
    assert referral["field_accuracy"]["claimant_name"] == 1.0
    assert referral["field_accuracy"]["signature_presence"] == 1.0
