"""Engine-aware preprocessing pipeline construction utilities."""

from __future__ import annotations

from typing import Any, Callable

from src.preprocessing.image_preprocessing import (
    ImagePreprocessor,
    GrayscaleStage,
    ContrastStage,
    DenoiseStage,
    DeskewStage,
    BinarizeStage,
)
from src.preprocessing.image_checking import PageQualityMetrics
from src.utils.logger import get_logger

logger = get_logger(__name__)

STEP_ORDER = ("grayscale", "contrast", "denoise", "deskew", "binarize")
THRESHOLD_KEYS = ("skew_abs", "blur_min", "contrast_min", "noise_min")


def _is_step_profile(payload: dict[str, Any]) -> bool:
    """Return whether a mapping looks like a direct stage profile."""
    return any(step_name in payload for step_name in STEP_ORDER)


def _is_threshold_profile(payload: dict[str, Any]) -> bool:
    """Return whether a mapping looks like a direct thresholds profile."""
    return any(key in payload for key in THRESHOLD_KEYS)


def _resolve_profile(
    payload: dict[str, Any],
    *,
    engine_name: str,
    label: str,
    validator: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """
    Resolve flat or engine-specific profile payload to one profile mapping.

    Supports:
    - flat profile: `{grayscale: true, ...}`
    - engine-specific profile: `{tesseract: {...}, paddle: {...}}`
    - engine-specific with fallback: `{default: {...}, ...}`
    """
    if validator(payload):
        return payload

    selected = payload.get(engine_name, payload.get("default"))
    if selected is None:
        raise ValueError(
            f"Missing {label} profile for engine '{engine_name}'. "
            f"Provide '{engine_name}' or 'default'."
        )
    if not isinstance(selected, dict):
        raise ValueError(
            f"{label} profile for engine '{engine_name}' must be a mapping."
        )
    return selected


def _validate_thresholds(thresholds: dict[str, Any], *, engine_name: str) -> None:
    """Validate that all expected threshold keys exist for engine resolution."""
    missing = [key for key in THRESHOLD_KEYS if key not in thresholds]
    if missing:
        raise ValueError(
            f"Missing thresholds for engine '{engine_name}': {', '.join(missing)}"
        )


def _build_preprocessor(
    preprocessing_cfg: dict[str, Any],
    thresholds: dict[str, Any],
    metrics: PageQualityMetrics,
    *,
    engine_name: str,
) -> ImagePreprocessor:
    """Build preprocessor from resolved stage profile and thresholds."""
    stages = []

    if should_apply_step(
        "grayscale",
        preprocessing_cfg.get("grayscale", False),
        metrics,
        thresholds,
    ):
        stages.append(GrayscaleStage())

    if should_apply_step(
        "contrast",
        preprocessing_cfg.get("contrast", False),
        metrics,
        thresholds,
    ):
        stages.append(ContrastStage())

    if should_apply_step(
        "denoise",
        preprocessing_cfg.get("denoise", False),
        metrics,
        thresholds,
    ):
        stages.append(DenoiseStage())

    if should_apply_step(
        "deskew",
        preprocessing_cfg.get("deskew", False),
        metrics,
        thresholds,
    ):
        stages.append(DeskewStage(threshold=float(thresholds["skew_abs"])))

    if should_apply_step(
        "binarize",
        preprocessing_cfg.get("binarize", False),
        metrics,
        thresholds,
    ):
        stages.append(BinarizeStage())

    logger.debug(
        "Preprocessing steps added for engine '%s': %s",
        engine_name,
        [stage.name for stage in stages],
    )
    return ImagePreprocessor(stages)


def should_apply_step(
    step_name: str,
    mode: str | bool,
    metrics: PageQualityMetrics,
    thresholds: dict[str, float],
) -> bool:
    """
    Boolean to ascertain if a preprocessing step is to be added to the pipeline.

    Checks the preprocessing configuration file to determine if a step is
    - Always applied (TRUE)
    - Never applied (FALSE)
    - Conditionally applied, depending on a set threshold (CHECK)

    Args:
        step_name (str): Name of step.
        mode (str | bool): Configured setting for step.
        metrics (PageQualityMetrics): The current quality metrics of the input document.
        thresholds (dict[str, float]): Set thresholds to check against, from the configuration YAML.

    Returns:
        bool: True/False on whether the step should be executed.
    """
    normalized_mode = mode.lower().strip() if isinstance(mode, str) else mode

    if normalized_mode is True or normalized_mode == "true":
        logger.debug("Preprocessing step %s: Config set to TRUE.", step_name)
        return True

    if normalized_mode is False or normalized_mode == "false":
        logger.debug("Preprocessing step %s: Config set to FALSE.", step_name)
        return False

    if normalized_mode != "check":
        raise ValueError(f"Unsupported preprocessing mode for {step_name}: {mode}")

    logger.debug("Preprocessing step %s: Config set to CHECK.", step_name)
    if step_name == "deskew":
        return abs(metrics.skew) > thresholds["skew_abs"]

    if step_name == "denoise":
        return metrics.noise > thresholds["noise_min"]

    if step_name == "binarize":
        return (
            metrics.blur_score < thresholds["blur_min"]
            or metrics.contrast < thresholds["contrast_min"]
        )

    if step_name == "contrast":
        return metrics.contrast < thresholds["contrast_min"]

    if step_name == "grayscale":
        return True

    raise ValueError(f"Unknown preprocessing step: {step_name}")


def build_preprocessor_for_engine(
    engine_name: str,
    config: dict[str, Any],
    metrics: PageQualityMetrics,
) -> ImagePreprocessor:
    """
    Build an engine-specific preprocessing pipeline from config and page metrics.

    Args:
        engine_name (str): OCR engine identifier, for example `tesseract` or `paddle`.
        config (dict[str, Any]): YAML preprocessing config mapping (flat or
            engine-scoped).
        metrics (PageQualityMetrics): Measured page quality metrics.

    Returns:
        ImagePreprocessor: Engine-specific preprocessing pipeline.
    """
    preprocessing_root = config.get("preprocessing")
    thresholds_root = config.get("thresholds")

    if not isinstance(preprocessing_root, dict):
        raise ValueError("`preprocessing` section must be a mapping.")
    if not isinstance(thresholds_root, dict):
        raise ValueError("`thresholds` section must be a mapping.")

    preprocessing_cfg = _resolve_profile(
        preprocessing_root,
        engine_name=engine_name,
        label="preprocessing",
        validator=_is_step_profile,
    )
    thresholds = _resolve_profile(
        thresholds_root,
        engine_name=engine_name,
        label="thresholds",
        validator=_is_threshold_profile,
    )
    _validate_thresholds(thresholds, engine_name=engine_name)

    return _build_preprocessor(
        preprocessing_cfg,
        thresholds,
        metrics,
        engine_name=engine_name,
    )
