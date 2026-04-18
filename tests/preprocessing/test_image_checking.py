"""Unit tests for page-quality metrics checks."""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from src.preprocessing.image_checking import PageQualityMetrics, page_quality_metrics
from src.preprocessing.image_preprocessing import DeskewStage


def test_page_quality_metrics_for_flat_image_has_expected_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.fromarray(np.full((6, 8), 120, dtype=np.uint8), mode="L")

    monkeypatch.setattr(DeskewStage, "compute_skew_angle", staticmethod(lambda _gray: 3.25))

    metrics = page_quality_metrics(image)

    assert isinstance(metrics, PageQualityMetrics)
    assert metrics.width == 8
    assert metrics.height == 6
    assert metrics.blur_score == pytest.approx(0.0)
    assert metrics.noise == pytest.approx(0.0)
    assert metrics.contrast == pytest.approx(0.0)
    assert metrics.brightness == pytest.approx(120.0)
    assert metrics.skew == pytest.approx(3.25)


def test_page_quality_metrics_for_non_uniform_rgb_image_reports_non_zero_variation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    array = np.zeros((5, 7, 3), dtype=np.uint8)
    array[:, :3, :] = (255, 255, 255)
    array[:, 3:, :] = (0, 0, 0)
    image = Image.fromarray(array, mode="RGB")

    monkeypatch.setattr(DeskewStage, "compute_skew_angle", staticmethod(lambda _gray: 0.0))

    metrics = page_quality_metrics(image)

    assert metrics.width == 7
    assert metrics.height == 5
    assert metrics.contrast > 0
    assert 0 <= metrics.brightness <= 255
    assert metrics.blur_score >= 0
    assert metrics.noise >= 0
