"""Unit tests for shared YAML config loading helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import load_yaml_config


def test_load_yaml_config_reads_mapping_payload(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    expected = {"service": {"enabled": True, "name": "med-ocr"}}
    config_path.write_text(yaml.safe_dump(expected), encoding="utf-8")

    loaded = load_yaml_config(config_path)

    assert loaded == expected


def test_load_yaml_config_raises_when_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="Config not found"):
        load_yaml_config(missing_path)


def test_load_yaml_config_raises_when_yaml_is_empty(tmp_path: Path) -> None:
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty YAML mapping"):
        load_yaml_config(config_path)


def test_load_yaml_config_raises_when_yaml_is_not_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "list.yaml"
    config_path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty YAML mapping"):
        load_yaml_config(config_path)
