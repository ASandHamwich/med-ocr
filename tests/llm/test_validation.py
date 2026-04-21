"""Unit tests for LLM output validation and normalization."""

from __future__ import annotations

from src.llm.validation import (
    normalize_llm_output,
    validate_llm_classification,
    validate_llm_extraction,
)


def test_validate_llm_classification_maps_alias_to_canonical_label() -> None:
    result = validate_llm_classification({"document_type": "Medical Certificate"})
    assert result.document_type == "medical_certificate"


def test_validate_llm_classification_unknown_value_becomes_unsupported() -> None:
    result = validate_llm_classification({"document_type": "contract"})
    assert result.document_type == "unsupported"


def test_validate_llm_extraction_coerces_signature_presence_to_bool() -> None:
    result = validate_llm_extraction(
        "referral_letter",
        {
            "claimant_name": "John Doe",
            "provider_name": "Sample Provider",
            "signature_presence": "false",
            "total_amount_paid": None,
            "total_approved_amount": None,
            "total_requested_amount": None,
        },
    )

    assert result.fields["signature_presence"] is False


def test_normalize_llm_output_builds_expected_receipt_shape() -> None:
    final_json = normalize_llm_output(
        "receipt",
        {
            "claimant_name": "John Doe",
            "claimant_address": "123 Main St",
            "claimant_date_of_birth": "01/01/1990",
            "provider_name": "Sample Clinic",
            "tax_amount": "3.65",
            "total_amount": "49.28",
        },
    )

    assert final_json["claimant_name"] == "John Doe"
    assert final_json["tax_amount"] == 365
    assert final_json["total_amount"] == 4928
