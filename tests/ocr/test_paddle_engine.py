"""Unit tests for YAML-driven Paddle OCR engine configuration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image
import pytest
import yaml

# Avoid remote model source checks during module import in test environment.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import src.ocr.engine.paddleocr as paddle_module
from src.ocr.engine.paddleocr import PaddleOCREngine, _load_paddle_config_from_yaml


def _write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "ocr.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_load_paddle_config_reads_ocr_section_payload(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "ocr": {
                "paddle": {
                    "init_kwargs": {"lang": "en"},
                    "ocr_kwargs": {"cls": True},
                }
            }
        },
    )

    cfg = _load_paddle_config_from_yaml(config_path)

    assert cfg == {"init_kwargs": {"lang": "en"}, "ocr_kwargs": {"cls": True}}


def test_load_paddle_config_rejects_invalid_paddle_section(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"ocr": {"paddle": "invalid"}})

    with pytest.raises(ValueError, match="`paddle` section must be a mapping"):
        _load_paddle_config_from_yaml(config_path)


def test_paddle_engine_rejects_non_mapping_init_kwargs(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {"ocr": {"paddle": {"init_kwargs": "invalid"}}},
    )

    with pytest.raises(ValueError, match="init_kwargs"):
        PaddleOCREngine(config_path=config_path)


def test_paddle_engine_rejects_non_mapping_ocr_kwargs(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {"ocr": {"paddle": {"init_kwargs": {}, "ocr_kwargs": "invalid"}}},
    )

    with pytest.raises(ValueError, match="ocr_kwargs"):
        PaddleOCREngine(config_path=config_path)


def test_paddle_engine_passes_init_kwargs_to_paddleocr_constructor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "ocr": {
                "paddle": {
                    "init_kwargs": {"lang": "en", "use_gpu": False},
                    "ocr_kwargs": {"cls": True},
                }
            }
        },
    )
    captured: dict[str, Any] = {}

    class FakePaddleOCR:
        def __init__(self, **kwargs: Any):
            captured["init_kwargs"] = kwargs

        def predict(self, _array, **_kwargs: Any):
            return []

    monkeypatch.setattr(paddle_module, "PaddleOCR", FakePaddleOCR)

    engine = PaddleOCREngine(config_path=config_path)

    assert engine.init_kwargs == {"lang": "en", "use_gpu": False}
    assert engine.ocr_kwargs == {"cls": True}
    assert captured["init_kwargs"] == {"lang": "en", "use_gpu": False}


def test_paddle_run_page_uses_predict_and_maps_output_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "ocr": {
                "paddle": {
                    "init_kwargs": {"lang": "en"},
                    "ocr_kwargs": {"cls": True},
                }
            }
        },
    )
    captured: dict[str, Any] = {}

    class FakePaddleOCR:
        def __init__(self, **_kwargs: Any):
            pass

        def predict(self, array, **kwargs: Any):
            captured["array_shape"] = array.shape
            captured["kwargs"] = kwargs
            return [[
                (
                    [(0, 0), (10, 0), (10, 5), (0, 5)],
                    ("hello", 0.9),
                ),
                (
                    [(12, 0), (20, 0), (20, 5), (12, 5)],
                    ("   ", 0.1),
                ),
                (
                    [(0, 8), (10, 8), (10, 14), (0, 14)],
                    ("world", 0.7),
                ),
            ]]

    monkeypatch.setattr(paddle_module, "PaddleOCR", FakePaddleOCR)

    engine = PaddleOCREngine(config_path=config_path)
    result = engine.run_page(Image.new("RGB", (40, 20), color=(255, 255, 255)), page_number=3)

    assert captured["kwargs"] == {"cls": True}
    assert captured["array_shape"] == (20, 40, 3)
    assert result.page_number == 3
    assert result.engine_name == "paddle"
    assert result.full_text == "hello\nworld"
    assert result.avg_confidence == pytest.approx(0.8)
    assert len(result.spans) == 2
    assert result.spans[0].bbox == [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)]
    assert result.spans[1].text == "world"


def test_paddle_run_page_handles_empty_prediction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        {"ocr": {"paddle": {"init_kwargs": {}, "ocr_kwargs": {}}}},
    )

    class FakePaddleOCR:
        def __init__(self, **_kwargs: Any):
            pass

        def predict(self, _array, **_kwargs: Any):
            return []

    monkeypatch.setattr(paddle_module, "PaddleOCR", FakePaddleOCR)

    engine = PaddleOCREngine(config_path=config_path)
    result = engine.run_page(Image.new("RGB", (12, 8), color=(255, 255, 255)))

    assert result.full_text == ""
    assert result.spans == []
    assert result.avg_confidence is None


def test_paddle_run_page_supports_dict_prediction_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "ocr": {
                "paddle": {
                    "init_kwargs": {"lang": "en"},
                    "ocr_kwargs": {},
                }
            }
        },
    )

    class FakePaddleOCR:
        def __init__(self, **_kwargs: Any):
            pass

        def predict(self, _array, **_kwargs: Any):
            return [
                {
                    "dt_polys": [
                        [(0, 0), (10, 0), (10, 5), (0, 5)],
                        [(0, 8), (10, 8), (10, 14), (0, 14)],
                    ],
                    "rec_texts": ["hello", "world"],
                    "rec_scores": [0.9, 0.7],
                }
            ]

    monkeypatch.setattr(paddle_module, "PaddleOCR", FakePaddleOCR)

    engine = PaddleOCREngine(config_path=config_path)
    result = engine.run_page(Image.new("RGB", (40, 20), color=(255, 255, 255)))

    assert result.full_text == "hello\nworld"
    assert len(result.spans) == 2
    assert result.spans[0].text == "hello"
    assert result.spans[0].bbox == [(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)]
    assert result.avg_confidence == pytest.approx(0.8)
