# Normalisation

This package converts raw extraction outputs into stable API response payloads.

## Files

- `helper.py`
  - Scalar normalization helpers:
    - text cleanup
    - provider-name cleanup
    - integer parsing
    - money normalization
    - date normalization
- `builder.py`
  - Document-type response builders:
    - `build_receipt_response`
    - `build_medical_certificate_response`
    - `build_referral_letter_response`
    - `build_final_json` dispatcher

## Why It Matters

Extractors and LLM outputs may return mixed types (`str`, `float`, partial text, etc.).
Normalization ensures downstream API consumers get consistent field shapes.

## Usage

Both pipelines call normalization near the end:
- OCR pipeline: after extractor output
- LLM pipeline: after extraction validation
