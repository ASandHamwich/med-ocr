"""Unit tests for referral-letter field extraction."""

from __future__ import annotations

from PIL import Image, ImageDraw

from src.extraction.extractors.referral_letter import ReferralLetterExtractor
from src.ocr.result import OCRDocumentResult
from tests.helpers.ocr_result_factory import make_document_result as _document
from tests.helpers.ocr_result_factory import make_span as _span


def _blank_page(
    width: int = 1000,
    height: int = 1000,
) -> Image.Image:
    """
    Build a plain white page image for extractor tests.

    Args:
        width (int): Image width.
        height (int): Image height.

    Returns:
        Image.Image: White RGB image.
    """
    return Image.new("RGB", (width, height), color="white")


def _page_with_signature_scribble(
    width: int = 1000,
    height: int = 1000,
) -> Image.Image:
    """
    Build a test page with a handwritten-like scribble in lower section.

    Args:
        width (int): Image width.
        height (int): Image height.

    Returns:
        Image.Image: RGB image containing a signature-like mark.
    """
    page = _blank_page(width=width, height=height)
    draw = ImageDraw.Draw(page)
    draw.line([(260, 760), (330, 785), (390, 768), (470, 800), (560, 775)], fill="black", width=4)
    draw.line([(330, 800), (355, 812), (382, 804)], fill="black", width=3)
    return page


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
        "signature_presence": False,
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


def test_extract_claimant_name_from_identity_block_colon_line() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [
            _span("Healthway Screening @ Centrepoint", 20, 20, 520, 50),
            _span("D:", 20, 120, 60, 150),
            _span("JOHN DOE", 90, 120, 260, 150),
            _span("ID: S1234567A", 90, 180, 320, 210),
            _span("IC: S9876543Z", 350, 180, 580, 210),
            _span("Kind regards,", 80, 460, 260, 490),
            _span("DR. SAMPLE LEE", 100, 520, 330, 550),
        ],
        full_text="Referral details. Kind regards, DR. SAMPLE LEE",
        height=1000,
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["claimant_name"] == "JOHN DOE"
    assert extracted["signature_presence"] is False


def test_extract_signature_presence_false_for_typed_signoff_only() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [
            _span("Kind regards,", 80, 640, 260, 670),
            _span("DR. SAMPLE LEE", 100, 700, 330, 730),
        ],
        full_text="Kind regards,\nDR. SAMPLE LEE",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["signature_presence"] is False


def test_extract_with_pages_signature_presence_true_for_handwritten_like_scribble() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [
            _span("Healthway Screening @ Centrepoint", 20, 20, 520, 50),
            _span("D:", 20, 120, 60, 150),
            _span("JOHN DOE", 90, 120, 260, 150),
            _span("ID: S1234567A", 90, 180, 320, 210),
            _span("IC: S9876543Z", 350, 180, 580, 210),
            _span("Kind regards,", 80, 620, 260, 650),
            _span("DR. SAMPLE LEE", 100, 680, 330, 710),
        ],
        height=1000,
    )
    page = _page_with_signature_scribble()

    extracted = extractor.extract_with_pages(ocr_result, [page])

    assert extracted["claimant_name"] == "JOHN DOE"
    assert extracted["signature_presence"] is True


def test_extract_with_pages_signature_presence_false_for_typed_signoff_without_scribble() -> None:
    extractor = ReferralLetterExtractor()
    ocr_result = _document(
        [
            _span("Healthway Screening @ Centrepoint", 20, 20, 520, 50),
            _span("D:", 20, 120, 60, 150),
            _span("JOHN DOE", 90, 120, 260, 150),
            _span("ID: S1234567A", 90, 180, 320, 210),
            _span("IC: S9876543Z", 350, 180, 580, 210),
            _span("Kind regards,", 80, 620, 260, 650),
            _span("DR. SAMPLE LEE", 100, 680, 330, 710),
        ],
        height=1000,
    )
    page = _blank_page()

    extracted = extractor.extract_with_pages(ocr_result, [page])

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
