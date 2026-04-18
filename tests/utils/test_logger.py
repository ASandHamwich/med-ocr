"""Unit tests for logging utility helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

import src.utils.logger as logger_module


def test_parse_level_accepts_string_and_int_inputs() -> None:
    assert logger_module._parse_level("info") == logging.INFO
    assert logger_module._parse_level("WARNING") == logging.WARNING
    assert logger_module._parse_level(logging.ERROR) == logging.ERROR


def test_parse_level_raises_for_invalid_input() -> None:
    with pytest.raises(ValueError, match="Invalid log level"):
        logger_module._parse_level("not-a-level")


def test_load_logging_config_reads_yaml_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "logging.yaml"
    payload = {"version": 1, "root": {"level": "INFO", "handlers": []}}
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    loaded = logger_module.load_logging_config(config_path)

    assert loaded == payload


def test_load_logging_config_raises_when_file_is_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="Logging config not found"):
        logger_module.load_logging_config(missing)


def test_load_logging_config_raises_for_empty_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "logging.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty YAML mapping"):
        logger_module.load_logging_config(config_path)


def test_ensure_file_handler_directories_creates_parents_and_expands_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    log_root = tmp_path / "service-logs"
    monkeypatch.setenv("TEST_LOG_ROOT", str(log_root))
    config: dict[str, Any] = {
        "handlers": {
            "file": {"filename": "$TEST_LOG_ROOT/app.log"},
            "console": {"class": "logging.StreamHandler"},
        }
    }

    logger_module._ensure_file_handler_directories(config)

    assert config["handlers"]["file"]["filename"] == str(log_root / "app.log")
    assert log_root.exists()


def test_override_level_updates_root_handlers_and_logger_entries() -> None:
    config: dict[str, Any] = {
        "root": {"level": "INFO", "handlers": ["console"]},
        "handlers": {
            "console": {"level": "INFO", "class": "logging.StreamHandler"},
            "file": {"class": "logging.FileHandler", "filename": "logs/app.log"},
        },
        "loggers": {
            "uvicorn": {"level": "INFO", "handlers": [], "propagate": True},
            "app": {"handlers": ["console"], "propagate": True},
        },
    }

    logger_module._override_level(config, "DEBUG")

    assert config["root"]["level"] == "DEBUG"
    assert config["handlers"]["console"]["level"] == "DEBUG"
    assert "level" not in config["handlers"]["file"]
    assert config["loggers"]["uvicorn"]["level"] == "DEBUG"
    assert "level" not in config["loggers"]["app"]


def test_setup_logging_applies_config_and_returns_named_logger(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "logging.yaml"
    payload = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"standard": {"format": "%(levelname)s %(message)s"}},
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "INFO",
                "formatter": "standard",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.FileHandler",
                "level": "INFO",
                "formatter": "standard",
                "filename": str(tmp_path / "logs" / "app.log"),
            },
        },
        "root": {"level": "INFO", "handlers": ["console", "file"]},
        "loggers": {
            "uvicorn": {"level": "INFO", "handlers": [], "propagate": True},
        },
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_dict_config(config: dict[str, Any]) -> None:
        captured["config"] = config

    monkeypatch.setattr(logger_module.logging.config, "dictConfig", fake_dict_config)

    app_logger = logger_module.setup_logging(
        app_name="med_ocr.tests",
        config_path=config_path,
        log_level="WARNING",
    )

    assert app_logger.name == "med_ocr.tests"
    assert captured["config"]["root"]["level"] == "WARNING"
    assert captured["config"]["handlers"]["console"]["level"] == "WARNING"
    assert captured["config"]["handlers"]["file"]["level"] == "WARNING"
    assert (tmp_path / "logs").exists()


def test_get_logger_returns_named_logger() -> None:
    logger = logger_module.get_logger("custom.logger")
    assert logger.name == "custom.logger"
