"""Unit tests for referral-letter field extraction."""

from __future__ import annotations

from src.extraction.extractors.referral_letter import ReferralLetterExtractor
from src.ocr.result import OCRDocumentResult
from tests.helpers.ocr_result_factory import make_document_result as _document
from tests.helpers.ocr_result_factory import make_span as _span


def test_extract_returns_expected_fields_for_structured_referral_letter() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [
            _span("Sunrise Specialist Centre", 20, 20, 340, 40),
            _span("Claimant Name", 20, 80, 220, 100),
            _span("Alice Lim", 260, 80, 380, 100),
            _span("Total Amount Paid", 20, 120, 260, 140),
            _span("$120.00", 300, 120, 400, 140),
            _span("Total Approved Amount", 20, 160, 300, 180),
            _span("SGD 80.00", 320, 160, 460, 180),
            _span("Total Requested Amount", 20, 200, 320, 220),
            _span("100.00", 340, 200, 430, 220),
        ],
        full_text="Referral summary. Signed by Dr Tan.",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted == {
        "claimant_name": "Alice Lim",
        "provider_name": "Sunrise Specialist Centre",
        "signature_presence": True,
        "total_amount_paid": "$120.00",
        "total_approved_amount": "SGD 80.00",
        "total_requested_amount": "100.00",
    }


def test_extract_signature_presence_false_when_no_keywords() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [_span("Referral Note", 20, 20, 220, 40)],
        full_text="Referral note without confirmation footer.",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["signature_presence"] is False


def test_extract_returns_none_for_missing_amount_anchors_and_empty_provider() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [_span("   ", 20, 20, 220, 40)],
        full_text="General referral details.",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["provider_name"] is None
    assert extracted["total_amount_paid"] is None
    assert extracted["total_approved_amount"] is None
    assert extracted["total_requested_amount"] is None


def test_extract_provider_name_returns_none_for_empty_pages() -> None:
    extractor = ReferralLetterExtractor()

    extracted = extractor.extract(OCRDocumentResult(pages=[]))

    assert extracted["provider_name"] is None
