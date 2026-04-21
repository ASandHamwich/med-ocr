# Extraction

This package contains document-specific field extraction logic over normalized OCR outputs.

## Structure

- `registry.py`
  - Maps document types to extractor instances.
- `extractors/`
  - Concrete extractors:
    - `ReceiptExtractor`
    - `MedicalCertificateExtractor`
    - `ReferralLetterExtractor`
- `helpers/`
  - Shared geometry/span/text helper functions used by extractors.

## Runtime Role

Within the OCR pipeline:
1. classifier predicts document type
2. extractor is selected from `EXTRACTOR_REGISTRY`
3. extractor returns raw fields
4. normalizer converts raw fields to API output schema

## Design Notes

- Extractors are heuristic by nature and intentionally document-layout aware.
- Referral extractor optionally accepts page images (`extract_with_pages`) for handwritten-signature detection.
- The extraction package is currently only used in the OCR pipeline.
