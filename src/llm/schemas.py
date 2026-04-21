"""Typed schema helpers for LLM classification and extraction payloads."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

DocumentType = Literal[
    "receipt",
    "medical_certificate",
    "referral_letter",
    "unsupported",
]

SUPPORTED_DOCUMENT_TYPES: set[DocumentType] = {
    "receipt",
    "medical_certificate",
    "referral_letter",
    "unsupported",
}

EXTRACTION_FIELDS: dict[DocumentType, tuple[str, ...]] = {
    "receipt": (
        "claimant_name",
        "claimant_address",
        "claimant_date_of_birth",
        "provider_name",
        "tax_amount",
        "total_amount",
    ),
    "medical_certificate": (
        "claimant_name",
        "claimant_address",
        "claimant_date_of_birth",
        "diagnosis_name",
        "discharge_date_time",
        "icd_code",
        "provider_name",
        "submission_date_time",
        "date_of_mc",
        "mc_days",
    ),
    "referral_letter": (
        "claimant_name",
        "provider_name",
        "signature_presence",
        "total_amount_paid",
        "total_approved_amount",
        "total_requested_amount",
    ),
    "unsupported": tuple(),
}

_DOCUMENT_TYPE_ALIASES: dict[str, DocumentType] = {
    "receipt": "receipt",
    "medical_certificate": "medical_certificate",
    "medical certificate": "medical_certificate",
    "medical-certificate": "medical_certificate",
    "referral_letter": "referral_letter",
    "referral letter": "referral_letter",
    "referral-letter": "referral_letter",
    "unsupported": "unsupported",
    "unknown": "unsupported",
    "other": "unsupported",
}


@dataclass(slots=True)
class LLMClassificationResult:
    """Classification output parsed from LLM response JSON."""

    document_type: DocumentType


@dataclass(slots=True)
class LLMExtractionResult:
    """Extraction payload parsed from LLM response JSON."""

    document_type: DocumentType
    fields: dict[str, Any]


def coerce_document_type(value: Any) -> DocumentType:
    """
    Convert loosely formatted label text into a supported document type.

    Args:
        value (Any): Raw label value from model output.

    Returns:
        DocumentType: Canonical document type label.
    """
    key = str(value or "").strip().lower().replace("_", " ")
    return _DOCUMENT_TYPE_ALIASES.get(key, "unsupported")


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """
    Parse the first JSON object from a model response string.

    Args:
        raw_text (str): Raw model output text.

    Returns:
        dict[str, Any]: Parsed JSON object.

    Raises:
        ValueError: If no valid JSON object can be parsed.
    """
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Model returned empty content.")

    cleaned = _strip_markdown_code_fence(cleaned)

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for start in (match.start() for match in re.finditer(r"\{", cleaned)):
        try:
            payload, _ = decoder.raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload

    raise ValueError("Model response does not contain a valid JSON object.")


def _strip_markdown_code_fence(text: str) -> str:
    """
    Remove optional markdown code-fence wrappers around JSON.

    Args:
        text (str): Potential fenced payload.

    Returns:
        str: Unfenced content.
    """
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()
