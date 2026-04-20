from src.extraction.extractors.receipt import ReceiptExtractor
from src.extraction.extractors.medical_certificate import MedicalCertificateExtractor
from src.extraction.extractors.referral_letter import ReferralLetterExtractor

EXTRACTOR_REGISTRY = {
    "receipt": ReceiptExtractor(),
    "medical_certificate": MedicalCertificateExtractor(),
    "referral_letter": ReferralLetterExtractor(),
}