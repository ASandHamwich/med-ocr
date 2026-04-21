# LLM Module

This package contains LLM-facing abstractions and helpers used by the LLM pipeline.

## Files

- `base.py`
  - `BaseLLMClient` abstract interface for JSON multimodal completion.
- `litellm_client.py`
  - Concrete LiteLLM-backed implementation.
  - Handles:
    - image -> data URL conversion
    - request payload assembly
    - response content extraction
    - JSON parsing
- `prompts.py`
  - Prompt config loader and prompt builders.
  - Reads `config/llm_prompts.yaml`.
- `schemas.py`
  - LLM document-type aliases and extraction field maps.
  - JSON parsing helpers.
- `validation.py`
  - Validates/coerces model payloads.
  - Normalizes LLM output through `src/normalisation`.

## Runtime Integration

Used by `src/api/pipeline/llm_pipeline.py`:
- classification call
- extraction call
- output validation + normalization

## Config Inputs

From `config/ocr.yaml -> llm`:
- `enabled`
- `client`
- `model`
- `temperature`
- `max_tokens`
- `timeout_seconds`
- `max_pages`
- credential env variable names (`api_key_env`, optional `api_base_env`)

## Limitations

- Current client implementation is LiteLLM only (`client=litellm`).
- Pipeline assumes JSON-only model behavior; malformed responses raise validation errors.
