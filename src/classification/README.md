# Classification

This package contains the rule-based document classifier used by the OCR pipeline.

## File

- `document_classifier.py`
  - `DocumentClassifier`
  - `ClassificationResult`
  - helper dataclasses for compiled keyword/regex rules
  - config loader helper: `build_document_classifier(...)`

## How It Works

1. OCR text is normalized (lowercase + punctuation cleanup + whitespace collapse).
2. Per-class keyword rules are scored.
3. Per-class regex rules are scored.
4. Lightweight heuristics apply bonus scores (for robustness to OCR noise).
5. Top-scoring class is returned if score >= `min_score_threshold`.

If no class meets threshold:
- classifier returns `document_type=None`
- OCR pipeline raises unsupported document error.

## Configuration

Rules are loaded from `config/document_classifier.yaml`:
- `min_score_threshold`
- `classes.<document_type>.keywords`
- `classes.<document_type>.regex`

## Notes

- This classifier is only used by the classical OCR path.
- LLM pipeline performs classification through model inference instead.
