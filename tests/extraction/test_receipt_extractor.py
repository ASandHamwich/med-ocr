"""Unit tests for receipt field extraction."""

from __future__ import annotations

from src.extraction.extractors.receipt import ReceiptExtractor
from tests.helpers.ocr_result_factory import make_document_result as _document
from tests.helpers.ocr_result_factory import make_span as _span


def test_extract_returns_expected_fields_for_structured_receipt() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("Invoice", 20, 10, 220, 30),
            _span("ACME CLINIC", 20, 40, 260, 60),
            _span("Claimant Name", 20, 100, 220, 120),
            _span("Jane Doe", 260, 100, 380, 120),
            _span("Claimant Address", 20, 140, 240, 160),
            _span("123 Main St", 260, 140, 420, 160),
            _span("Date of Birth", 20, 180, 220, 200),
            _span("01/02/1990", 260, 180, 380, 200),
            _span("GST", 20, 220, 80, 240),
            _span("1.23", 260, 220, 320, 240),
            _span("Total Amount Paid", 20, 260, 260, 280),
            _span("$45.67", 300, 260, 380, 280),
        ]
    )

    extracted = extractor.extract(ocr_result)

    assert extracted == {
        "claimant_name": "Jane Doe",
        "claimant_address": "123 Main St",
        "claimant_date_of_birth": "01/02/1990",
        "provider_name": "ACME CLINIC",
        "tax_amount": "1.23",
        "total_amount": "$45.67",
    }


def test_extract_claimant_address_uses_below_fallback_with_extended_distance() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("Receipt", 20, 10, 140, 30),
            _span("Sunrise Clinic", 20, 40, 220, 60),
            _span("Claimant Address", 20, 200, 220, 220),
            _span("Block 100, Unit 10", 20, 360, 340, 390),
        ]
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["claimant_address"] == "Block 100, Unit 10"


def test_extract_claimant_dob_falls_back_to_full_text_when_anchor_missing() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("Tax Invoice", 20, 10, 220, 30),
            _span("Wellness Clinic", 20, 40, 220, 60),
        ],
        full_text="Patient details\nDOB: 2024-07-15\nOther notes",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["claimant_date_of_birth"] == "2024-07-15"


def test_extract_returns_none_values_when_receipt_has_no_spans() -> None:
    extractor = ReceiptExtractor()
    extracted = extractor.extract(_document([], full_text=""))

    assert extracted == {
        "claimant_name": None,
        "claimant_address": None,
        "claimant_date_of_birth": None,
        "provider_name": None,
        "tax_amount": None,
        "total_amount": None,
    }


def test_extract_provider_name_skips_ignored_header_lines() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("Receipt", 20, 10, 140, 30),
            _span("Tax Invoice", 20, 35, 220, 55),
            _span("Sunrise Medical Centre", 20, 60, 320, 80),
        ]
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["provider_name"] == "Sunrise Medical Centre"


def test_extract_provider_name_checks_only_first_eight_top_spans() -> None:
    extractor = ReceiptExtractor()
    ignored = [
        "receipt",
        "invoice",
        "gst",
        "subtotal",
        "total",
        "tax invoice",
        "receipt",
        "total",
    ]
    spans = [
        _span(text, 20, 20 + index * 20, 220, 35 + index * 20)
        for index, text in enumerate(ignored)
    ]
    spans.append(_span("Ninth Clinic", 20, 200, 220, 220))
    ocr_result = _document(spans)

    extracted = extractor.extract(ocr_result)

    assert extracted["provider_name"] is None


def test_extract_uses_reconstructed_lines_for_split_tax_and_total_labels() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("Tax Invoice", 20, 10, 220, 30),
            _span("HEALTH CLINIC", 20, 40, 260, 60),
            _span("GST REG NO", 20, 80, 180, 100),
            _span("M123456789X", 260, 80, 430, 100),
            _span("GST", 20, 130, 70, 150),
            _span("@", 80, 130, 90, 150),
            _span("8%", 100, 130, 130, 150),
            _span("$1.23", 300, 130, 360, 150),
            _span("TOTAL", 20, 170, 90, 190),
            _span("AMOUNT", 100, 171, 190, 191),
            _span("PAID", 200, 169, 260, 189),
            _span("$45.67", 300, 170, 380, 190),
        ]
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["tax_amount"] == "$1.23"
    assert extracted["total_amount"] == "$45.67"


def test_extract_claimant_identity_from_patient_id_block_layout() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("SAMPLE CLINIC", 20, 10, 220, 30),
            _span("PATIENT ID NO.", 20, 90, 220, 110),
            _span("S1234567A", 260, 90, 380, 110),
            _span("JOHN DOE", 20, 120, 220, 140),
            _span("123SAMPLE ST #01-01", 20, 150, 320, 170),
            _span("GST", 20, 220, 80, 240),
            _span("$1.23", 300, 220, 360, 240),
            _span("TOTAL", 20, 260, 90, 280),
            _span("AMOUNT", 100, 260, 190, 280),
            _span("PAID", 200, 260, 260, 280),
            _span("$45.67", 300, 260, 380, 280),
        ]
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["claimant_name"] == "JOHN DOE"
    assert extracted["claimant_address"] == "123SAMPLE ST #01-01"
    assert extracted["tax_amount"] == "$1.23"
    assert extracted["total_amount"] == "$45.67"


def test_extract_claimant_name_trims_non_name_tail_spans_from_patient_block() -> None:
    extractor = ReceiptExtractor()
    ocr_result = _document(
        [
            _span("SAMPLE CLINIC", 20, 10, 220, 30),
            _span("PATIENT ID NO.", 20, 90, 220, 110),
            _span("S1234567A", 260, 90, 380, 110),
            _span("JOHN DOE", 20, 120, 220, 140),
            _span("D.", 280, 121, 320, 141),
            _span(":", 340, 121, 350, 141),
            _span("123SAMPLE ST #01-01", 20, 150, 320, 170),
            _span("GST @", 20, 220, 90, 240),
            _span("$1.23", 300, 220, 360, 240),
            _span("TOTAL", 20, 260, 90, 280),
            _span("AMOUNT", 100, 260, 190, 280),
            _span("PAID", 200, 260, 260, 280),
            _span("$45.67", 300, 260, 380, 280),
        ]
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["claimant_name"] == "JOHN DOE"
    assert extracted["claimant_address"] == "123SAMPLE ST #01-01"
