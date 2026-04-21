"""Unit tests for rule-based document classification."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.classification.document_classifier import (
    DocumentClassifier,
    build_document_classifier,
)
from src.ocr.result import OCRDocumentResult, OCRPageResult


def _ocr_document(text: str) -> OCRDocumentResult:
    """Create an OCRDocumentResult with a single page for classification tests."""
    page = OCRPageResult(
        page_number=1,
        full_text=text,
        spans=[],
        avg_confidence=None,
        engine_name="test",
        width=100,
        height=100,
    )
    return OCRDocumentResult(pages=[page])


def _base_config(min_score_threshold: int = 5) -> dict:
    """Return a compact but representative classifier configuration."""
    return {
        "min_score_threshold": min_score_threshold,
        "classes": {
            "receipt": {
                "keywords": {"invoice": 3, "gst": 4},
                "regex": [
                    {
                        "pattern": r"\b\d+\.\d{2}\b",
                        "weight": 1,
                        "label": "regex:money",
                    }
                ],
            },
            "medical_certificate": {
                "keywords": {
                    "medical certificate": 8,
                    "hospital/clinic": 4,
                },
                "regex": [],
            },
            "referral_letter": {
                "keywords": {"referral": 6},
                "regex": [],
            },
        },
    }


def test_build_document_classifier_loads_yaml_config(tmp_path: Path) -> None:
    config = _base_config(min_score_threshold=7)
    config_path = tmp_path / "document_classifier.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    classifier = build_document_classifier(config_path)

    assert isinstance(classifier, DocumentClassifier)
    assert classifier.min_score_threshold == 7
    assert set(classifier.config["classes"]) == {
        "receipt",
        "medical_certificate",
        "referral_letter",
    }


def test_classify_returns_best_document_type_when_threshold_is_met() -> None:
    classifier = DocumentClassifier(config=_base_config(min_score_threshold=5))
    result = classifier.classify(_ocr_document("Tax invoice with GST amount 12.30"))

    assert result.document_type == "receipt"
    assert result.scores["receipt"] >= 8
    assert "kw:invoice" in result.matched_features["receipt"]
    assert "kw:gst" in result.matched_features["receipt"]


def test_classify_returns_none_when_best_score_is_below_threshold() -> None:
    classifier = DocumentClassifier(config=_base_config(min_score_threshold=20))
    result = classifier.classify(_ocr_document("Invoice only"))

    assert result.document_type is None
    assert result.scores["receipt"] < 20


def test_normalize_text_handles_ocr_punctuation_noise() -> None:
    normalized = DocumentClassifier._normalize_text(
        "‘Thank you for seeing ; pt, Kind regards: DR.’"
    )

    assert normalized == "thank you for seeing pt kind regards dr"


def test_classify_referral_with_noisy_punctuation_text() -> None:
    config = {
        "min_score_threshold": 5,
        "classes": {
            "receipt": {"keywords": {"invoice": 3}, "regex": []},
            "medical_certificate": {
                "keywords": {"medical certificate": 8},
                "regex": [],
            },
            "referral_letter": {
                "keywords": {
                    "thank you for seeing": 3,
                    "kind regards": 2,
                    "pt.": 1,
                },
                "regex": [
                    {
                        "pattern": r"\bdr\.?\b",
                        "weight": 1,
                        "label": "regex:dr",
                    }
                ],
            },
        },
    }
    classifier = DocumentClassifier(config=config)

    noisy_text = "‘Thank you for seeing the above pt, Kind regards, DR. SAMPLE LEE"
    result = classifier.classify(_ocr_document(noisy_text))

    assert result.document_type == "referral_letter"
    assert result.scores["referral_letter"] >= 7
    assert "kw:thank you for seeing" in result.matched_features["referral_letter"]
    assert "kw:kind regards" in result.matched_features["referral_letter"]
    assert "kw:pt." in result.matched_features["referral_letter"]
    assert "regex:dr" in result.matched_features["referral_letter"]


def test_receipt_money_heuristic_adds_bonus_score() -> None:
    classifier = DocumentClassifier(config=_base_config(min_score_threshold=0))
    result = classifier.classify(_ocr_document("1.00 2.00 3.00"))

    assert result.scores["receipt"] == 4
    assert "heuristic:many_money_values" in result.matched_features["receipt"]


def test_referral_long_prose_heuristic_adds_bonus_score() -> None:
    classifier = DocumentClassifier(config=_base_config(min_score_threshold=0))
    long_text = "referral " + "word " * 85
    result = classifier.classify(_ocr_document(long_text))

    assert result.scores["referral_letter"] == 9
    assert "heuristic:long_referral_prose" in result.matched_features["referral_letter"]


def test_validate_config_raises_when_classes_key_missing() -> None:
    with pytest.raises(ValueError, match="top-level 'classes' key"):
        DocumentClassifier(config={"min_score_threshold": 5})


def test_validate_config_raises_for_invalid_regex_rule_shape() -> None:
    config = {
        "min_score_threshold": 5,
        "classes": {
            "receipt": {
                "keywords": {},
                "regex": [{"pattern": r"\binvoice\b"}],
            }
        },
    }

    with pytest.raises(ValueError, match="must contain 'pattern' and 'weight'"):
        DocumentClassifier(config=config)
