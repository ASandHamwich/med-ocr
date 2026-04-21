# Extractor Implementations

This folder contains concrete extractor classes keyed by document type.

## Files

- `base.py`
  - `BaseExtractor` interface and `RawExtraction` type aliases.
- `receipt.py`
  - Receipt-focused heuristics:
    - line-anchor amount extraction (`GST @`, `TOTAL AMOUNT PAID`, etc.)
    - provider detection from top spans
    - patient-block heuristic for claimant identity fields
- `medical_certificate.py`
  - Anchor-based extraction for MC fields
  - fallback date/name/address logic
- `referral_letter.py`
  - identity-block name extraction around ID/IC lines
  - provider extraction
  - conservative handwritten signature detection from page image + OCR masks
  - amount anchor extraction (if present)

## Contract

All extractors return raw fields (possibly noisy/inconsistent types). Final schema cleanup is performed in `src/normalisation`.

## Caveats

- Heuristics depend on OCR quality and document layout.
- Signature detection is conservative and intentionally avoids typed sign-off false positives.
