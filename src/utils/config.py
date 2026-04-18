"""Shared helpers for loading YAML-based configuration files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """
    Load a YAML config file and returns a dictionary payload.

    Args:
        config_path (str | Path): Path to the YAML config file.

    Returns:
        dict[str, Any]: Parsed YAML mapping.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file content is empty or not a mapping.
    """
    path = Path(config_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)

    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Config must be a non-empty YAML mapping: {path}")

    return payload
