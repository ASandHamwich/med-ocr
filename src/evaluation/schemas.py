"""Typed schemas used by evaluation metrics helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvaluationCase:
    """
    One evaluation sample pairing expected and predicted extraction payloads.

    Fields are intentionally stored as generic mappings because each document
    type has a different schema.

    Attributes:
        document_type (str): Gold document label for the sample.
        expected (dict[str, Any]): Expected extraction payload.
        predicted (dict[str, Any]): Predicted extraction payload.
    """

    document_type: str
    expected: dict[str, Any]
    predicted: dict[str, Any]
