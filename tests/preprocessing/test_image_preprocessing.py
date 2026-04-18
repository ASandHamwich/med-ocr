"""Unit tests for preprocessing stage implementations and orchestrator."""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from src.preprocessing.image_preprocessing import (
    BinarizeStage,
    ContrastStage,
    DeskewStage,
    DenoiseStage,
    GrayscaleStage,
    ImagePreprocessor,
    PreprocessMetadata,
)


def _rgb_image(width: int = 8, height: int = 6) -> Image.Image:
    """Create a small synthetic RGB image with non-uniform content."""
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[..., 0] = np.arange(width, dtype=np.uint8)
    array[..., 1] = 100
    array[..., 2] = 200
    return Image.fromarray(array, mode="RGB")


def test_preprocess_metadata_default_factory_creates_independent_lists() -> None:
    first = PreprocessMetadata()
    second = PreprocessMetadata()

    first.steps_applied.append("grayscale")

    assert first.steps_applied == ["grayscale"]
    assert second.steps_applied == []


def test_image_preprocessor_run_page_applies_stages_in_order() -> None:
    processor = ImagePreprocessor(stages=[GrayscaleStage(), DenoiseStage()])

    processed, metadata = processor.run_page(_rgb_image())

    assert isinstance(processed, Image.Image)
    assert processed.mode == "L"
    assert metadata.steps_applied == ["grayscale", "denoise"]


def test_image_preprocessor_run_pages_returns_processed_images_and_metadata() -> None:
    processor = ImagePreprocessor(stages=[GrayscaleStage()])

    processed_pages, metadata_list = processor.run_pages([_rgb_image(4, 4), _rgb_image(5, 3)])

    assert len(processed_pages) == 2
    assert len(metadata_list) == 2
    assert all(page.mode == "L" for page in processed_pages)
    assert metadata_list[0].steps_applied == ["grayscale"]
    assert metadata_list[1].steps_applied == ["grayscale"]
    assert metadata_list[0] is not metadata_list[1]


def test_grayscale_stage_static_conversion_handles_grayscale_and_rgb() -> None:
    gray = np.array([[0, 10], [20, 30]], dtype=np.uint8)
    rgb = np.dstack([gray, gray, gray])

    same_gray = GrayscaleStage.image_to_grayscale(gray)
    converted = GrayscaleStage.image_to_grayscale(rgb)

    assert same_gray is gray
    assert converted.shape == gray.shape
    assert converted.ndim == 2


def test_contrast_stage_apply_records_step_and_returns_image() -> None:
    stage = ContrastStage()
    metadata = PreprocessMetadata()

    result = stage.apply(_rgb_image(), metadata)

    assert isinstance(result, Image.Image)
    assert result.mode == "L"
    assert metadata.steps_applied == ["contrast"]


def test_denoise_stage_light_denoise_preserves_shape() -> None:
    stage = DenoiseStage()
    array = np.random.default_rng(7).integers(0, 255, size=(7, 9), dtype=np.uint8)

    denoised = stage.light_denoise(array)

    assert denoised.shape == array.shape
    assert denoised.dtype == array.dtype


def test_deskew_compute_skew_angle_returns_zero_for_blank_image() -> None:
    blank = np.zeros((20, 40), dtype=np.uint8)

    angle = DeskewStage.compute_skew_angle(blank)

    assert angle == 0.0


def test_deskew_apply_does_not_rotate_when_angle_below_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = DeskewStage(threshold=2.0)
    metadata = PreprocessMetadata()
    calls = {"count": 0}

    monkeypatch.setattr(DeskewStage, "compute_skew_angle", staticmethod(lambda _array: 1.5))

    def fake_deskew(array: np.ndarray, angle: float) -> np.ndarray:
        calls["count"] += 1
        return array

    monkeypatch.setattr(DeskewStage, "deskew_image", staticmethod(fake_deskew))

    result = stage.apply(_rgb_image(), metadata)

    assert isinstance(result, Image.Image)
    assert metadata.skew_angle == 1.5
    assert metadata.steps_applied == []
    assert calls["count"] == 0


def test_deskew_apply_rotates_when_angle_above_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = DeskewStage(threshold=2.0)
    metadata = PreprocessMetadata()
    calls = {"count": 0}

    monkeypatch.setattr(DeskewStage, "compute_skew_angle", staticmethod(lambda _array: 3.1))

    def fake_deskew(array: np.ndarray, angle: float) -> np.ndarray:
        calls["count"] += 1
        assert angle == 3.1
        return array

    monkeypatch.setattr(DeskewStage, "deskew_image", staticmethod(fake_deskew))

    result = stage.apply(_rgb_image(), metadata)

    assert isinstance(result, Image.Image)
    assert metadata.skew_angle == 3.1
    assert metadata.steps_applied == ["deskew"]
    assert calls["count"] == 1


def test_binarize_stage_apply_produces_binary_output_and_records_step() -> None:
    stage = BinarizeStage()
    metadata = PreprocessMetadata()

    result = stage.apply(_rgb_image(12, 10), metadata)
    values = np.unique(np.array(result))

    assert result.mode == "L"
    assert set(values.tolist()).issubset({0, 255})
    assert metadata.steps_applied == ["binarize"]
