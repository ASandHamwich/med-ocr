"""
Public evaluation utilities for metric computation and SQLite persistence.

This package exposes two complementary usage patterns:
1. lightweight in-memory scoring helpers (`evaluate_cases`)
2. persistent run tracking backed by SQLite (`create_document`, `evaluate_run`)
"""

from src.evaluation.db import get_connection, init_db
from src.evaluation.evaluator import evaluate_run, print_run_summary
from src.evaluation.metrics import (
    compute_field_metrics,
    compute_run_metrics,
    evaluate_cases,
)
from src.evaluation.repository import (
    create_document,
    create_run,
    get_document,
    get_run,
    insert_field_evaluations,
    insert_ocr_artifacts,
    insert_run_metrics,
)
from src.evaluation.schemas import EvaluationCase

__all__ = [
    "EvaluationCase",
    "compute_field_metrics",
    "compute_run_metrics",
    "create_document",
    "create_run",
    "evaluate_cases",
    "evaluate_run",
    "get_connection",
    "get_document",
    "get_run",
    "init_db",
    "insert_field_evaluations",
    "insert_ocr_artifacts",
    "insert_run_metrics",
    "print_run_summary",
]
