"""Unit tests for preprocessing pipeline builder and step decisions."""

from __future__ import annotations

import pytest

from src.preprocessing.image_checking import PageQualityMetrics
from src.preprocessing.image_preprocessing import (
    BinarizeStage,
    ContrastStage,
    DeskewStage,
    DenoiseStage,
    GrayscaleStage,
)
from src.preprocessing.pipeline import (
    build_preprocessor_for_engine,
    should_apply_step,
)


def _metrics(
    *,
    blur_score: float = 50.0,
    noise: float = 5.0,
    contrast: float = 25.0,
    brightness: float = 120.0,
    width: int = 1000,
    height: int = 1400,
    skew: float = 0.0,
) -> PageQualityMetrics:
    return PageQualityMetrics(
        blur_score=blur_score,
        noise=noise,
        contrast=contrast,
        brightness=brightness,
        width=width,
        height=height,
        skew=skew,
    )


def _thresholds() -> dict[str, float]:
    return {
        "skew_abs": 2.0,
        "blur_min": 40.0,
        "contrast_min": 20.0,
        "noise_min": 8.0,
    }


def _engine_config() -> dict:
    thresholds = _thresholds()
    return {
        "preprocessing": {
            "tesseract": {
                "grayscale": True,
                "contrast": True,
                "denoise": "check",
                "deskew": "check",
                "binarize": True,
            },
            "paddle": {
                "grayscale": True,
                "contrast": "check",
                "denoise": False,
                "deskew": "check",
                "binarize": False,
            },
            "default": {
                "grayscale": True,
                "contrast": False,
                "denoise": False,
                "deskew": "check",
                "binarize": False,
            },
        },
        "thresholds": {
            "tesseract": thresholds,
            "paddle": thresholds,
            "default": thresholds,
        },
    }


def test_should_apply_step_honors_true_false_modes() -> None:
    metrics = _metrics()
    thresholds = _thresholds()

    assert should_apply_step("contrast", True, metrics, thresholds) is True
    assert should_apply_step("contrast", "true", metrics, thresholds) is True
    assert should_apply_step("contrast", False, metrics, thresholds) is False
    assert should_apply_step("contrast", "false", metrics, thresholds) is False


def test_should_apply_step_check_mode_uses_thresholds() -> None:
    thresholds = _thresholds()

    assert should_apply_step("grayscale", "check", _metrics(), thresholds) is True
    assert should_apply_step("deskew", "check", _metrics(skew=3.0), thresholds) is True
    assert should_apply_step("deskew", "check", _metrics(skew=1.0), thresholds) is False
    assert should_apply_step("denoise", "check", _metrics(noise=10.0), thresholds) is True
    assert should_apply_step("denoise", "check", _metrics(noise=7.5), thresholds) is False
    assert should_apply_step("contrast", "check", _metrics(contrast=15.0), thresholds) is True
    assert should_apply_step("contrast", "check", _metrics(contrast=30.0), thresholds) is False
    assert should_apply_step("binarize", "check", _metrics(blur_score=20.0), thresholds) is True
    assert should_apply_step("binarize", "check", _metrics(contrast=15.0), thresholds) is True
    assert should_apply_step("binarize", "check", _metrics(blur_score=60.0, contrast=30.0), thresholds) is False


def test_should_apply_step_raises_for_unsupported_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported preprocessing mode"):
        should_apply_step("contrast", "sometimes", _metrics(), _thresholds())


def test_should_apply_step_raises_for_unknown_step() -> None:
    with pytest.raises(ValueError, match="Unknown preprocessing step"):
        should_apply_step("sharpen", "check", _metrics(), _thresholds())


def test_build_preprocessor_for_engine_supports_flat_profile_grayscale_flag() -> None:
    config = {
        "preprocessing": {
            "grayscale": False,
            "contrast": True,
            "denoise": False,
            "deskew": False,
            "binarize": False,
        },
        "thresholds": _thresholds(),
    }

    preprocessor = build_preprocessor_for_engine("default", config, _metrics())

    assert [type(stage) for stage in preprocessor.stages] == [ContrastStage]


def test_build_preprocessor_for_engine_supports_flat_profile_check_steps() -> None:
    thresholds = _thresholds()
    config = {
        "preprocessing": {
            "grayscale": True,
            "contrast": False,
            "denoise": "check",
            "deskew": "check",
            "binarize": "check",
        },
        "thresholds": thresholds,
    }
    metrics = _metrics(skew=4.0, noise=12.0, blur_score=15.0, contrast=10.0)

    preprocessor = build_preprocessor_for_engine("default", config, metrics)

    assert [type(stage) for stage in preprocessor.stages] == [
        GrayscaleStage,
        DenoiseStage,
        DeskewStage,
        BinarizeStage,
    ]
    deskew_stage = preprocessor.stages[2]
    assert isinstance(deskew_stage, DeskewStage)
    assert deskew_stage.threshold == thresholds["skew_abs"]


def test_build_preprocessor_for_engine_flat_profile_can_return_no_stages() -> None:
    config = {
        "preprocessing": {
            "grayscale": False,
            "contrast": False,
            "denoise": False,
            "deskew": False,
            "binarize": False,
        },
        "thresholds": _thresholds(),
    }

    preprocessor = build_preprocessor_for_engine("default", config, _metrics())

    assert preprocessor.stages == []


def test_build_preprocessor_for_engine_selects_tesseract_profile() -> None:
    config = _engine_config()
    metrics = _metrics(skew=4.0, noise=12.0)

    preprocessor = build_preprocessor_for_engine("tesseract", config, metrics)

    assert [type(stage) for stage in preprocessor.stages] == [
        GrayscaleStage,
        ContrastStage,
        DenoiseStage,
        DeskewStage,
        BinarizeStage,
    ]


def test_build_preprocessor_for_engine_selects_lighter_paddle_profile() -> None:
    config = _engine_config()

    preprocessor = build_preprocessor_for_engine(
        "paddle",
        config,
        _metrics(skew=4.0, contrast=15.0, noise=12.0),
    )

    assert [type(stage) for stage in preprocessor.stages] == [
        GrayscaleStage,
        ContrastStage,
        DeskewStage,
    ]


def test_build_preprocessor_for_engine_uses_default_profile_when_engine_not_defined() -> None:
    config = _engine_config()

    preprocessor = build_preprocessor_for_engine(
        "some_future_engine",
        config,
        _metrics(skew=4.0, contrast=12.0, noise=15.0),
    )

    assert [type(stage) for stage in preprocessor.stages] == [
        GrayscaleStage,
        DeskewStage,
    ]


def test_build_preprocessor_for_engine_raises_when_required_thresholds_missing() -> None:
    config = _engine_config()
    del config["thresholds"]["paddle"]["noise_min"]

    with pytest.raises(ValueError, match="Missing thresholds"):
        build_preprocessor_for_engine("paddle", config, _metrics())
