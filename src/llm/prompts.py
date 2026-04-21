"""Prompt templates for LLM-based classification and extraction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.llm.schemas import DocumentType, EXTRACTION_FIELDS
from src.utils.config import load_yaml_config

DEFAULT_PROMPT_CONFIG_PATH = Path("config/llm_prompts.yaml")


@lru_cache(maxsize=4)
def load_prompt_config(
    config_path: str | Path = DEFAULT_PROMPT_CONFIG_PATH,
) -> dict[str, str]:
    """
    Load prompt templates from YAML configuration.

    Args:
        config_path (str | Path): Path to prompt config YAML.

    Returns:
        dict[str, str]: Prompt template mapping.

    Raises:
        ValueError: If required prompt keys are missing or invalid.
    """
    payload = load_yaml_config(config_path)

    required_keys = {
        "system_prompt",
        "classification_prompt",
        "extraction_prompt_template",
        "referral_signature_rule",
    }
    missing = [key for key in required_keys if not isinstance(payload.get(key), str)]
    if missing:
        raise ValueError(f"Prompt config is missing required string keys: {missing}")

    return {key: str(payload[key]) for key in required_keys}


def get_system_prompt(prompt_config: dict[str, str] | None = None) -> str:
    """
    Return the configured system prompt.

    Args:
        prompt_config (dict[str, str] | None): Optional loaded prompt config.

    Returns:
        str: System prompt text.
    """
    config = prompt_config or load_prompt_config()
    return config["system_prompt"]


def build_classification_prompt(prompt_config: dict[str, str] | None = None) -> str:
    """
    Build the classification prompt for image-only document type prediction.

    Args:
        prompt_config (dict[str, str] | None): Optional loaded prompt config.

    Returns:
        str: Prompt instructing model to classify into supported labels.
    """
    config = prompt_config or load_prompt_config()
    return config["classification_prompt"]


def build_extraction_prompt(
    document_type: DocumentType,
    prompt_config: dict[str, str] | None = None,
) -> str:
    """
    Build extraction prompt for the predicted document type.

    Args:
        document_type (DocumentType): Classified document type.
        prompt_config (dict[str, str] | None): Optional loaded prompt config.

    Returns:
        str: Prompt instructing structured extraction.
    """
    config = prompt_config or load_prompt_config()
    fields = EXTRACTION_FIELDS[document_type]
    fields_block = ", ".join(fields)

    signature_rule = ""
    if document_type == "referral_letter":
        signature_rule = f"\n{config['referral_signature_rule']}"

    return config["extraction_prompt_template"].format(
        document_type=document_type,
        fields_block=fields_block,
        signature_rule=signature_rule,
    )
