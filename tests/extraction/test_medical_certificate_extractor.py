"""Unit tests for medical-certificate field extraction."""

from __future__ import annotations

from src.extraction.extractors.medical_certificate import MedicalCertificateExtractor
from src.ocr.result import OCRDocumentResult, OCRPageResult, OCRSpan


def _bbox(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> list[tuple[float, float]]:
    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


def _span(
    text: str,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> OCRSpan:
    return OCRSpan(
        text=text,
        confidence=0.95,
        bbox=_bbox(x_min, y_min, x_max, y_max),
    )


def _document(
    spans: list[OCRSpan],
    *,
    full_text: str | None = None,
    width: int = 1000,
    height: int = 1400,
) -> OCRDocumentResult:
    page = OCRPageResult(
        page_number=1,
        full_text=full_text if full_text is not None else "\n".join(span.text for span in spans),
        spans=spans,
        avg_confidence=0.95 if spans else None,
        engine_name="test",
        width=width,
        height=height,
    )
    return OCRDocumentResult(pages=[page])


def test_extract_returns_expected_fields_for_structured_medical_certificate() -> None:
    extractor = MedicalCertificateExtractor()
    ocr_result = _document(
        [
            _span("Medical Certificate", 20, 10, 260, 30),
            _span("General Hospital", 20, 40, 240, 60),
            _span("Claimant Name", 20, 100, 220, 120),
            _span("John Tan", 260, 100, 380, 120),
            _span("Address", 20, 130, 140, 150),
            _span("Blk 123 Orchard Rd", 260, 130, 500, 150),
            _span("Date of Birth", 20, 160, 220, 180),
            _span("12/03/1988", 260, 160, 380, 180),
            _span("Diagnosis", 20, 190, 160, 210),
            _span("Acute bronchitis", 260, 190, 460, 210),
            _span("Discharge Date", 20, 220, 220, 240),
            _span("2024-08-12", 260, 220, 380, 240),
            _span("ICD Code", 20, 250, 160, 270),
            _span("J20.9", 260, 250, 340, 270),
            _span("Submission Date", 20, 280, 220, 300),
            _span("01-09-2024", 260, 280, 380, 300),
            _span("Date of MC", 20, 310, 180, 330),
            _span("02/09/2024", 260, 310, 380, 330),
        ],
        full_text="Medical leave granted for 5 days.",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted == {
        "claimant_name": "John Tan",
        "claimant_address": "Blk 123 Orchard Rd",
        "claimant_date_of_birth": "12/03/1988",
        "diagnosis_name": "Acute bronchitis",
        "discharge_date_time": "2024-08-12",
        "icd_code": "J20.9",
        "provider_name": "General Hospital",
        "submission_date_time": "01-09-2024",
        "date_of_mc": "02/09/2024",
        "mc_days": "5",
    }


def test_extract_uses_full_text_fallback_for_dates_and_days() -> None:
    extractor = MedicalCertificateExtractor()
    ocr_result = _document(
        [
            _span("Medical Certificate", 20, 10, 260, 30),
            _span("Sunrise Clinic", 20, 40, 220, 60),
        ],
        full_text="Patient DOB 2024-12-01. Certified for 2 days of leave.",
    )

    extracted = extractor.extract(ocr_result)

    assert extracted["provider_name"] == "Sunrise Clinic"
    assert extracted["claimant_date_of_birth"] == "2024-12-01"
    assert extracted["submission_date_time"] == "2024-12-01"
    assert extracted["date_of_mc"] == "2024-12-01"
    assert extracted["mc_days"] == "2"
    assert extracted["discharge_date_time"] is None


def test_extract_provider_name_returns_none_for_empty_pages() -> None:
    extractor = MedicalCertificateExtractor()

    extracted = extractor.extract(OCRDocumentResult(pages=[]))

    assert extracted["provider_name"] is None
