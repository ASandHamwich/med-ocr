"""Abstract client interface for model-backed LLM inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from PIL import Image


class BaseLLMClient(ABC):
    """Provider-agnostic interface for JSON-only multimodal completions."""

    @abstractmethod
    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        page_images: list[Image.Image],
    ) -> dict[str, Any]:
        """
        Execute an LLM request and parse a JSON object response.

        Args:
            system_prompt (str): System-level behavior instructions.
            user_prompt (str): Task-specific user prompt.
            page_images (list[Image.Image]): Ordered document page images.

        Returns:
            dict[str, Any]: Parsed model JSON object.
        """
        ...
