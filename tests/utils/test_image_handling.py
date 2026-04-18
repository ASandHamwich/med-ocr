"""Unit tests for image handling helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

import src.utils.image_handling as image_handling


def test_pil_to_np_returns_expected_shape_and_dtype() -> None:
    image = Image.new("RGB", (4, 3), color=(10, 20, 30))

    array = image_handling.pil_to_np(image)

    assert isinstance(array, np.ndarray)
    assert array.shape == (3, 4, 3)
    assert array.dtype == np.uint8
    assert tuple(array[0, 0]) == (10, 20, 30)


def test_np_to_pil_round_trip_grayscale_values() -> None:
    array = np.array([[0, 127], [255, 64]], dtype=np.uint8)

    image = image_handling.np_to_pil(array)

    assert isinstance(image, Image.Image)
    assert image.mode == "L"
    assert image.size == (2, 2)
    assert np.array_equal(np.array(image), array)


def test_ensure_grayscale_converts_rgb_and_logs_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    warning_messages: list[str] = []

    monkeypatch.setattr(image_handling.logger, "warning", warning_messages.append)

    gray = image_handling.ensure_grayscale(rgb)

    assert gray.ndim == 2
    assert gray.shape == (2, 3)
    assert len(warning_messages) == 1
    assert "not in grayscale" in warning_messages[0]


def test_ensure_grayscale_returns_existing_grayscale_without_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gray = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    warning_count = {"value": 0}

    def fake_warning(*_args: object, **_kwargs: object) -> None:
        warning_count["value"] += 1

    monkeypatch.setattr(image_handling.logger, "warning", fake_warning)

    result = image_handling.ensure_grayscale(gray)

    assert result is gray
    assert warning_count["value"] == 0
