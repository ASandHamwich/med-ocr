"""Unit tests for YAML-backed LLM prompt templates."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.llm.prompts import (
    build_classification_prompt,
    build_extraction_prompt,
    get_system_prompt,
    load_prompt_config,
)


def test_load_prompt_config_reads_required_keys(tmp_path: Path) -> None:
    prompt_config_path = tmp_path / "llm_prompts.yaml"
    prompt_config_path.write_text(
        yaml.safe_dump(
            {
                "system_prompt": "sys",
                "classification_prompt": "classify",
                "extraction_prompt_template": "extract {document_type} {fields_block}{signature_rule}",
                "referral_signature_rule": "handwritten-only",
            }
        ),
        encoding="utf-8",
    )

    load_prompt_config.cache_clear()
    config = load_prompt_config(prompt_config_path)

    assert config["system_prompt"] == "sys"
    assert config["classification_prompt"] == "classify"


def test_build_extraction_prompt_applies_referral_signature_rule() -> None:
    prompt_config = {
        "system_prompt": "sys",
        "classification_prompt": "classify",
        "extraction_prompt_template": "extract {document_type} {fields_block}{signature_rule}",
        "referral_signature_rule": "signature rule",
    }

    referral_prompt = build_extraction_prompt("referral_letter", prompt_config)
    receipt_prompt = build_extraction_prompt("receipt", prompt_config)

    assert "signature rule" in referral_prompt
    assert "signature rule" not in receipt_prompt
    assert "claimant_name" in receipt_prompt


def test_get_system_and_classification_prompt_from_explicit_config() -> None:
    prompt_config = {
        "system_prompt": "sys prompt",
        "classification_prompt": "classify prompt",
        "extraction_prompt_template": "extract {document_type} {fields_block}{signature_rule}",
        "referral_signature_rule": "signature rule",
    }

    assert get_system_prompt(prompt_config) == "sys prompt"
    assert build_classification_prompt(prompt_config) == "classify prompt"
