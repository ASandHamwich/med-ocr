# OCR Core

This package defines OCR result schemas and shared OCR post-processing used by both engines.

## Files

- `result.py`
  - Dataclasses:
    - `OCRSpan`
    - `OCRLine`
    - `OCRPageResult`
    - `OCRDocumentResult`
- `line_reconstruction.py`
  - Reconstructs visual lines from span-level OCR:
    - y-center clustering
    - left-to-right ordering
    - merged line bbox
- `engine/`
  - Concrete OCR adapters and factory.

## Why Line Reconstruction Exists

Many document anchors are split across multiple OCR spans (`TOTAL`, `AMOUNT`, `PAID`).
Line reconstruction creates higher-level `OCRLine` objects so extractors can match anchor phrases reliably.

## Downstream Consumers

- classifier uses `OCRDocumentResult.full_text`
- extractors use both:
  - span-level geometry (`OCRSpan`)
  - line-level text (`OCRLine`)
