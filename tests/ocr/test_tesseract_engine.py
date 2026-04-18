"""Unit tests for YAML-driven Tesseract OCR engine configuration."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest
from pytesseract import Output
import yaml

from src.ocr.engine.tesseract import TesseractOCREngine


def _write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "ocr.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_tesseract_engine_reads_defaults_from_yaml(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"ocr": {"tesseract": {}}})

    engine = TesseractOCREngine(config_path=config_path)

    assert engine.lang == "eng"
    assert engine.psm == 6
    assert engine.oem is None
    assert engine.extra_config == ""
    assert engine.image_to_data_kwargs == {}


def test_tesseract_engine_rejects_non_mapping_image_to_data_kwargs(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {"ocr": {"tesseract": {"image_to_data_kwargs": "invalid"}}},
    )

    with pytest.raises(ValueError, match="image_to_data_kwargs"):
        TesseractOCREngine(config_path=config_path)


def test_tesseract_engine_allows_reserved_kwargs_keys_and_overrides_them_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "ocr": {
                "tesseract": {
                    "lang": "eng",
                    "psm": 6,
                    "image_to_data_kwargs": {
                        "lang": "should-not-win",
                        "config": "--psm 1",
                        "output_type": "bad",
                    },
                }
            }
        },
    )
    engine = TesseractOCREngine(config_path=config_path)
    captured: dict[str, object] = {}

    def fake_image_to_data(image, *, lang, config, output_type, **kwargs):
        captured["lang"] = lang
        captured["config"] = config
        captured["output_type"] = output_type
        captured["kwargs"] = kwargs
        return {
            "text": [],
            "conf": [],
            "left": [],
            "top": [],
            "width": [],
            "height": [],
        }

    monkeypatch.setattr("src.ocr.engine.tesseract.pytesseract.image_to_data", fake_image_to_data)

    engine.run_page(Image.new("RGB", (10, 10), color=(255, 255, 255)))

    assert captured["lang"] == "eng"
    assert "--psm 6" in str(captured["config"])
    assert captured["output_type"] == Output.DICT
    assert captured["kwargs"] == {}


def test_run_page_uses_yaml_config_for_image_to_data_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "ocr": {
                "tesseract": {
                    "lang": "eng",
                    "psm": 7,
                    "oem": 1,
                    "config": "-c preserve_interword_spaces=1",
                    "image_to_data_kwargs": {"nice": 0},
                }
            }
        },
    )
    engine = TesseractOCREngine(config_path=config_path)
    captured: dict[str, object] = {}

    def fake_image_to_data(image, *, lang, config, output_type, **kwargs):
        captured["lang"] = lang
        captured["config"] = config
        captured["output_type"] = output_type
        captured["kwargs"] = kwargs
        return {
            "text": ["hello", ""],
            "conf": ["95", "-1"],
            "left": [1, 2],
            "top": [3, 4],
            "width": [5, 6],
            "height": [7, 8],
        }

    monkeypatch.setattr("src.ocr.engine.tesseract.pytesseract.image_to_data", fake_image_to_data)

    result = engine.run_page(Image.new("RGB", (20, 10), color=(255, 255, 255)), page_number=2)

    assert captured["lang"] == "eng"
    assert "--psm 7" in str(captured["config"])
    assert "--oem 1" in str(captured["config"])
    assert "preserve_interword_spaces=1" in str(captured["config"])
    assert captured["kwargs"] == {"nice": 0}
    assert result.page_number == 2
    assert result.engine_name == "tesseract"
    assert result.full_text == "hello"
    assert len(result.spans) == 1
    assert result.spans[0].confidence == 95.0
