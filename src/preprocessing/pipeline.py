from typing import Any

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

    if mode is True or mode == "true":
        logger.debug(f"Preprocessing step {step_name}: Config set to TRUE.")
        return True

    elif mode is False or mode == "false":
        logger.debug(f"Preprocessing step {step_name}: Config set to FALSE.")
        return False

    if mode != "check":
        raise ValueError(f"Unsupported preprocessing mode for {step_name}: {mode}")

    else:
        logger.debug(f"Preprocessing step {step_name}: Config set to CHECK.")
        # Checking against thresholds
        if step_name == "deskew":
            return abs(metrics.skew) > thresholds["skew_abs"]

        elif step_name == "denoise":
            return metrics.noise > thresholds["noise_min"]

        elif step_name == "binarize":
            return (
                metrics.blur_score < thresholds["blur_min"]
                or metrics.contrast < thresholds["contrast_min"]
            )

        elif step_name == "contrast":
            return metrics.contrast < thresholds["contrast_min"]

        elif step_name == "grayscale":
            return True
        
        else:
            raise ValueError(f"Unknown preprocessing step: {step_name}")


def build_preprocessor_from_config(
    config: dict[str, Any],
    metrics: PageQualityMetrics,
) -> ImagePreprocessor:
    """
    Builds preprocessing pipeline, as outlined in the preprocessing YAML file.

    Args:
        config (dict[str, Any]): dictConfig of YAML file.
        metrics (PageQualityMetrics): Page quality.

    Returns:
        ImagePreprocessor: Full preprocessing pipeline.
    """

    preprocessing_cfg = config["preprocessing"]
    thresholds = config["thresholds"]

    stages = []
    
    # Grayscale
    if should_apply_step(
        "grayscale",
        preprocessing_cfg.get("grayscale"),
        metrics,
        thresholds,
    ):
        stages.append(GrayscaleStage())

    # Contrast
    if should_apply_step(
        "contrast",
        preprocessing_cfg.get("contrast"),
        metrics,
        thresholds,
    ):
        stages.append(ContrastStage())


    # Denoise
    if should_apply_step(
        "denoise",
        preprocessing_cfg.get("denoise"),
        metrics,
        thresholds,
    ):
        stages.append(DenoiseStage())


    # Deskew
    if should_apply_step(
        "deskew",
        preprocessing_cfg.get("deskew"),
        metrics,
        thresholds,
    ):
        stages.append(DeskewStage(threshold=thresholds["skew_abs"]))


    # Binarize
    if should_apply_step(
        "binarize",
        preprocessing_cfg.get("binarize"),
        metrics,
        thresholds,
    ):
        stages.append(BinarizeStage())

    logger.debug(f"Preprocessing Steps Added: {str(stages)}")
    return ImagePreprocessor(stages)
