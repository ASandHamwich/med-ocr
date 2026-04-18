"""Centralized logging setup utilities for CLI and API entrypoints."""
import copy
import logging
import logging.config
import os
from pathlib import Path
from typing import Any

from src.utils.config import load_yaml_config

DEFAULT_LOGGER_NAME = "med_ocr"
DEFAULT_LOG_CONFIG_PATH = Path("config/logging.yaml")


def _parse_level(level: str | int) -> int:
    """
    Normalize log levels from int or string inputs.
    
    Args:
        level (str | int): Log level.
    
    Returns:
        int: Normalised log level to int. 
    """
    if isinstance(level, int):
        return level

    normalized = level.upper().strip()
    level_mapping = logging.getLevelNamesMapping()

    if normalized not in level_mapping:
        raise ValueError(f"Invalid log level: {level}")
    
    return level_mapping[normalized]


def load_logging_config(config_path: str | Path = DEFAULT_LOG_CONFIG_PATH) -> dict[str, Any]:
    """
    Load a logging dictConfig payload from a YAML file.

    Args:
        config_path (str | Path): Path to logging config YAML file.

    Returns:
        dict[str, Any]: Logging dictConfig.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML content is empty or not a mapping.
    """
    path = Path(config_path)

    try:
        return load_yaml_config(path)
    
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Logging config not found: {path}") from exc
    
    except ValueError as exc:
        raise ValueError(
            f"Logging config must be a non-empty YAML mapping: {path}"
        ) from exc


def _ensure_file_handler_directories(config: dict[str, Any]) -> None:
    """
    Create parent directories for file-based handlers declared in dictConfig.
    
    Args:
        config (dict[str, Any]): Logging dictConfig.
    
    Returns:
        None
    """
    handlers = config.get("handlers", {})
    if not isinstance(handlers, dict):
        return

    for handler in handlers.values():
        if not isinstance(handler, dict):
            continue

        filename = handler.get("filename")
        if not filename:
            continue

        expanded_filename = os.path.expandvars(str(filename))
        handler["filename"] = expanded_filename
        Path(expanded_filename).expanduser().parent.mkdir(parents=True, exist_ok=True)


def _override_level(config: dict[str, Any], log_level: str | int) -> None:
    """
    Apply a global level override across root, handlers, and named loggers.
    
    Args:
        config (dict[str, Any]): Logging dictConfig.
        log_level (str | int): Log level to apply global override.
    
    Returns:
        None
    """
    level_name = logging.getLevelName(_parse_level(log_level))

    root = config.get("root")
    if isinstance(root, dict):
        root["level"] = level_name

    handlers = config.get("handlers", {})
    if isinstance(handlers, dict):
        for handler in handlers.values():
            if isinstance(handler, dict) and "level" in handler:
                handler["level"] = level_name

    loggers = config.get("loggers", {})
    if isinstance(loggers, dict):
        for logger_cfg in loggers.values():
            if isinstance(logger_cfg, dict) and "level" in logger_cfg:
                logger_cfg["level"] = level_name


def setup_logging(
    app_name: str = DEFAULT_LOGGER_NAME,
    config_path: str | Path = DEFAULT_LOG_CONFIG_PATH,
    log_level: str | int | None = None,
) -> logging.Logger:
    """
    Configure application logging from a YAML dictConfig file.

    This function is intended to be called once during application startup
    (for example in FastAPI's `main.py`).

    Args:
        app_name (str): Name of logger.
        config_path (str | Path): Path to logging config YAML file. 
        log_level (str | int | None): Log level to apply a global override. 
    
    Returns:
        logging.Logger: Logger object to begin logging.
    """
    config = copy.deepcopy(load_logging_config(config_path))
    _ensure_file_handler_directories(config)

    if log_level is not None:
        _override_level(config, log_level)

    logging.config.dictConfig(config)

    logger = logging.getLogger(app_name)
    logger.debug("Logging configured from %s", config_path)
    return logger


def get_logger(name: str = DEFAULT_LOGGER_NAME) -> logging.Logger:
    """Return a named logger configured by `setup_logging`."""
    return logging.getLogger(name)
