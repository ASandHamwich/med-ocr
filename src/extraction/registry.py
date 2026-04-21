"""Registry mapping document types to extractor instances."""

from __future__ import annotations

from src.extraction.extractors.base import BaseExtractor
from src.extraction.extractors.medical_certificate import MedicalCertificateExtractor
from src.extraction.extractors.receipt import ReceiptExtractor
from src.extraction.extractors.referral_letter import ReferralLetterExtractor

EXTRACTOR_REGISTRY: dict[str, BaseExtractor] = {
    "receipt": ReceiptExtractor(),
    "medical_certificate": MedicalCertificateExtractor(),
    "referral_letter": ReferralLetterExtractor(),
}
