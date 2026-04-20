"""Builders that map extracted raw fields into normalized API responses."""

from src.normalisation.helper import (
    normalize_date,
    normalize_int,
    normalize_money_to_int,
    normalize_provider_name,
    normalize_text,
    )


def build_receipt_response(raw_fields: dict) -> dict:
    """
    Build a normalized response payload for receipt documents.

    Args:
        raw_fields (dict): Raw extracted receipt fields.

    Returns:
        dict: Receipt payload with normalized field values.
    """
    return {
        "claimant_name": normalize_text(raw_fields.get("claimant_name")),
        "claimant_address": normalize_text(raw_fields.get("claimant_address")),
        "claimant_date_of_birth": normalize_date(raw_fields.get("claimant_date_of_birth")),
        "provider_name": normalize_provider_name(raw_fields.get("provider_name")),
        "tax_amount": normalize_money_to_int(raw_fields.get("tax_amount")),
        "total_amount": normalize_money_to_int(raw_fields.get("total_amount")),
    }


def build_medical_certificate_response(raw_fields: dict) -> dict:
    """
    Build a normalized response payload for medical-certificate documents.

    Args:
        raw_fields (dict): Raw extracted medical-certificate fields.

    Returns:
        dict: Medical-certificate payload with normalized field values.
    """
    return {
        "claimant_name": normalize_text(raw_fields.get("claimant_name")),
        "claimant_address": normalize_text(raw_fields.get("claimant_address")),
        "claimant_date_of_birth": normalize_date(raw_fields.get("claimant_date_of_birth")),
        "diagnosis_name": normalize_text(raw_fields.get("diagnosis_name")),
        "discharge_date_time": normalize_date(raw_fields.get("discharge_date_time")),
        "icd_code": normalize_text(raw_fields.get("icd_code")),
        "provider_name": normalize_provider_name(raw_fields.get("provider_name")),
        "submission_date_time": normalize_date(raw_fields.get("submission_date_time")),
        "date_of_mc": normalize_date(raw_fields.get("date_of_mc")),
        "mc_days": normalize_int(raw_fields.get("mc_days")),
    }


def build_referral_letter_response(raw_fields: dict) -> dict:
    """
    Build a normalized response payload for referral-letter documents.

    Args:
        raw_fields (dict): Raw extracted referral-letter fields.

    Returns:
        dict: Referral-letter payload with normalized field values.
    """
    return {
        "claimant_name": normalize_text(raw_fields.get("claimant_name")),
        "provider_name": normalize_provider_name(raw_fields.get("provider_name")),
        "signature_presence": bool(raw_fields.get("signature_presence", False)),
        "total_amount_paid": normalize_money_to_int(raw_fields.get("total_amount_paid")),
        "total_approved_amount": normalize_money_to_int(raw_fields.get("total_approved_amount")),
        "total_requested_amount": normalize_money_to_int(raw_fields.get("total_requested_amount")),
    }


def build_final_json(document_type: str, raw_fields: dict) -> dict:
    """
    Dispatch to the correct response builder based on document type.

    Args:
        document_type (str): Classified document type.
        raw_fields (dict): Raw extracted fields for the document.

    Returns:
        dict: Normalized response payload for the matched document type.

    Raises:
        ValueError: If the document type is unsupported.
    """
    if document_type == "receipt":
        return build_receipt_response(raw_fields)

    if document_type == "medical_certificate":
        return build_medical_certificate_response(raw_fields)

    if document_type == "referral_letter":
        return build_referral_letter_response(raw_fields)

    raise ValueError(f"Unsupported document type: {document_type}")

def build_success_response(document_type: str, total_time: float, final_json: dict) -> dict:
    """
    Builds final response. 
    """
    return {
        "message": "Processing completed.",
        "result": {
            "document_type": document_type,
            "total_time": round(total_time, 2),
            "finalJson": final_json,
        },
    }