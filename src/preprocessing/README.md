# Preprocessing

This package implements reusable preprocessing stages and engine-specific stage selection.

## Files

- `image_preprocessing.py`
  - Stage primitives:
    - `GrayscaleStage`
    - `ContrastStage`
    - `DenoiseStage`
    - `DeskewStage`
    - `BinarizeStage`
  - Runner:
    - `ImagePreprocessor`
    - per-page metadata (`PreprocessMetadata`)
- `image_checking.py`
  - Quality metric computation:
    - blur
    - noise
    - contrast
    - brightness
    - skew
- `pipeline.py`
  - Builds engine-specific preprocessing chain from YAML profiles.
  - Supports stage mode:
    - `true`
    - `false`
    - `check` (threshold-driven)

## Config Mapping

`config/preprocessing.yaml` drives:
- `preprocessing.<engine>.<stage>`
- `thresholds.<engine>.<metric>`

Engine names map to OCR engine names used in runtime (`tesseract`, `paddle`, plus `default` fallback).

## Notes

- Preprocessing is currently used only by the OCR pipeline.
- LLM pipeline loads documents directly without this stage chain.
