"""LiteLLM-backed implementation of the provider-agnostic LLM client interface."""

from __future__ import annotations

import base64
from io import BytesIO
import os
import time
from typing import Any, Callable

from PIL import Image

from src.llm.base import BaseLLMClient
from src.llm.schemas import parse_json_object
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LiteLLMClient(BaseLLMClient):
    """JSON-oriented multimodal client implemented with LiteLLM."""

    def __init__(
        self,
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        timeout_seconds: int = 120,
        api_key_env: str = "OPENAI_API_KEY",
        api_base_env: str | None = None,
        extra_completion_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize a LiteLLM client with environment-driven credentials.

        Args:
            model (str): Model string accepted by LiteLLM.
            temperature (float): Sampling temperature.
            max_tokens (int): Completion token limit.
            timeout_seconds (int): Completion timeout in seconds.
            api_key_env (str): Environment variable name containing provider API key.
            api_base_env (str | None): Optional environment variable for API base URL.
            extra_completion_kwargs (dict[str, Any] | None): Additional LiteLLM kwargs.
        """
        if not model.strip():
            raise ValueError("LLM model must be a non-empty string.")

        self.model = model.strip()
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_seconds = int(timeout_seconds)
        self.api_key_env = api_key_env
        self.api_base_env = api_base_env
        self.extra_completion_kwargs = extra_completion_kwargs or {}
        self._completion_func: Callable[..., Any] | None = None

        logger.info(
            "LiteLLM client configured | model=%s | temperature=%s | max_tokens=%s | timeout_seconds=%s",
            self.model,
            self.temperature,
            self.max_tokens,
            self.timeout_seconds,
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LiteLLMClient":
        """
        Build a LiteLLM client from YAML-derived config mapping.

        Args:
            config (dict[str, Any]): LLM config payload.

        Returns:
            LiteLLMClient: Configured client.
        """
        return cls(
            model=str(config.get("model", "")).strip(),
            temperature=float(config.get("temperature", 0.0)),
            max_tokens=int(config.get("max_tokens", 2000)),
            timeout_seconds=int(config.get("timeout_seconds", 120)),
            api_key_env=str(config.get("api_key_env", "OPENAI_API_KEY")),
            api_base_env=(
                str(config["api_base_env"]) if config.get("api_base_env") else None
            ),
            extra_completion_kwargs=config.get("extra_completion_kwargs") or {},
        )

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        page_images: list[Image.Image],
    ) -> dict[str, Any]:
        """
        Execute a multimodal completion and parse model response JSON.

        Args:
            system_prompt (str): System instructions for output behavior.
            user_prompt (str): Task prompt for classification/extraction.
            page_images (list[Image.Image]): Document pages in reading order.

        Returns:
            dict[str, Any]: Parsed JSON object from model response.
        """
        if not page_images:
            raise ValueError("LLM call requires at least one page image.")

        completion = self._get_completion_func()
        call_start = time.perf_counter()
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": self._build_user_content(user_prompt, page_images),
            },
        ]

        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_seconds,
            **self.extra_completion_kwargs,
        }

        api_key = os.getenv(self.api_key_env, "").strip()
        if api_key:
            call_kwargs["api_key"] = api_key

        if self.api_base_env:
            api_base = os.getenv(self.api_base_env, "").strip()
            if api_base:
                call_kwargs["api_base"] = api_base

        logger.info(
            "LiteLLM request started | model=%s | pages=%s | system_prompt_chars=%s | user_prompt_chars=%s",
            self.model,
            len(page_images),
            len(system_prompt),
            len(user_prompt),
        )
        try:
            response = completion(**call_kwargs)
            raw_content = self._extract_content_text(response)
            parsed = parse_json_object(raw_content)
        except Exception:
            logger.exception("LiteLLM request failed | model=%s", self.model)
            raise

        elapsed = time.perf_counter() - call_start
        logger.info(
            "LiteLLM request completed | model=%s | elapsed=%.2fs",
            self.model,
            elapsed,
        )
        logger.debug(
            "LiteLLM parsed payload keys=%s",
            sorted(parsed.keys()),
        )
        return parsed

    def _get_completion_func(self) -> Callable[..., Any]:
        """Load `litellm.completion` lazily so OCR-only path can run without LiteLLM import."""
        if self._completion_func is None:
            try:
                from litellm import completion as litellm_completion
            except ImportError as exc:
                raise ImportError(
                    "LiteLLM is not installed. Add `litellm` to project dependencies."
                ) from exc
            logger.debug("LiteLLM completion function loaded.")
            self._completion_func = litellm_completion
        return self._completion_func

    @staticmethod
    def _build_user_content(
        user_prompt: str,
        page_images: list[Image.Image],
    ) -> list[dict[str, Any]]:
        """
        Build multimodal user content list with prompt text and page image data URLs.

        Args:
            user_prompt (str): Task prompt.
            page_images (list[Image.Image]): Ordered page images.

        Returns:
            list[dict[str, Any]]: LiteLLM/OpenAI-compatible multimodal content blocks.
        """
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for index, image in enumerate(page_images, start=1):
            content.append({"type": "text", "text": f"Page {index} image:"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": LiteLLMClient._to_data_url(image)},
                }
            )
        return content

    @staticmethod
    def _to_data_url(image: Image.Image) -> str:
        """
        Encode a page image as PNG data URL for multimodal model input.

        Args:
            image (Image.Image): Page image.

        Returns:
            str: `data:image/png;base64,...` URL.
        """
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def _extract_content_text(response: Any) -> str:
        """
        Extract textual content from common LiteLLM response shapes.

        Args:
            response (Any): Raw completion response object.

        Returns:
            str: Model content text.

        Raises:
            ValueError: If content cannot be extracted.
        """
        if isinstance(response, dict):
            choices = response.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    joined = " ".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict)
                    ).strip()
                    if joined:
                        return joined

        choices = getattr(response, "choices", None)
        if choices:
            first = choices[0]
            message = getattr(first, "message", None)
            if message is not None:
                content = getattr(message, "content", None)
                if isinstance(content, str):
                    return content

        raise ValueError("Unable to parse content from LiteLLM response.")
