"""Validation and normalization helpers for LLM pipeline outputs."""

from __future__ import annotations

from typing import Any

from src.llm.schemas import (
    DocumentType,
    EXTRACTION_FIELDS,
    LLMClassificationResult,
    LLMExtractionResult,
    coerce_document_type,
)
from src.normalisation.builder import build_final_json


def validate_llm_classification(payload: dict[str, Any]) -> LLMClassificationResult:
    """
    Validate model classification output payload.

    Args:
        payload (dict[str, Any]): Parsed JSON payload from LLM response.

    Returns:
        LLMClassificationResult: Canonical classification result.
    """
    doc_type = coerce_document_type(payload.get("document_type"))
    return LLMClassificationResult(document_type=doc_type)


def validate_llm_extraction(
    document_type: DocumentType,
    payload: dict[str, Any],
) -> LLMExtractionResult:
    """
    Validate and coerce extraction payload to expected field shape.

    Args:
        document_type (DocumentType): Document type used to select field schema.
        payload (dict[str, Any]): Parsed JSON payload from LLM extraction response.

    Returns:
        LLMExtractionResult: Canonical extraction result with expected keys.
    """
    if document_type == "unsupported":
        return LLMExtractionResult(document_type=document_type, fields={})

    expected_fields = EXTRACTION_FIELDS[document_type]
    fields: dict[str, Any] = {name: payload.get(name) for name in expected_fields}

    if document_type == "referral_letter":
        fields["signature_presence"] = _coerce_bool(fields.get("signature_presence"))

    return LLMExtractionResult(document_type=document_type, fields=fields)


def normalize_llm_output(
    document_type: DocumentType,
    raw_fields: dict[str, Any],
) -> dict[str, Any]:
    """
    Normalize validated LLM extraction fields to final API shape.

    Args:
        document_type (DocumentType): Document type for normalization mapping.
        raw_fields (dict[str, Any]): Raw extracted fields.

    Returns:
        dict[str, Any]: Final normalized JSON payload.
    """
    if document_type == "unsupported":
        return {}
    return build_final_json(document_type, raw_fields)


def _coerce_bool(value: Any) -> bool:
    """
    Convert mixed-type truthy/falsy payload value to strict boolean.

    Args:
        value (Any): Value to coerce.

    Returns:
        bool: Coerced boolean.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)

    lowered = str(value).strip().lower()
    if lowered in {"true", "t", "1", "yes", "y"}:
        return True
    if lowered in {"false", "f", "0", "no", "n", ""}:
        return False
    return False
