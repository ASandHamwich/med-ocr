"""Page-quality metric computation helpers used by preprocessing decisions."""

from dataclasses import dataclass

import cv2
from PIL import Image

from src.utils.image_handling import pil_to_np
from src.preprocessing.image_preprocessing import DeskewStage, GrayscaleStage
from src.utils.logger import get_logger


@dataclass
class PageQualityMetrics:
    """Computed quality signals used to decide conditional preprocessing stages."""

    blur_score: float
    noise: float
    contrast: float
    brightness: float
    width: int
    height: int
    skew: float


logger = get_logger(__name__)


def page_quality_metrics(image: Image.Image) -> PageQualityMetrics:
    """
    Compute objective quality metrics from one input page.

    Args:
        image (Image.Image): Input page image.

    Returns:
        PageQualityMetrics: Measured blur/noise/contrast/brightness/size/skew.
    """
    logger.info("Performing quality check on image...")
    # Metrics are computed in grayscale so thresholds remain comparable across engines.
    gray = GrayscaleStage.image_to_grayscale(pil_to_np(image))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(laplacian.var())
    noise = float(laplacian.std())
    contrast = float(gray.std())
    brightness = float(gray.mean())
    skew = float(DeskewStage.compute_skew_angle(gray))

    metrics = PageQualityMetrics(
        blur_score=blur_score,
        noise=noise,
        contrast=contrast,
        brightness=brightness,
        width=image.size[0],
        height=image.size[1],
        skew=skew,
    )

    logger.info(
        (
            "Image Metrics -- | Blur: %.4f | Noise: %.4f | Contrast: %.4f | "
            "Brightness: %.4f | Width: %s | Height: %s | Skew: %.4f |"
        ),
        metrics.blur_score,
        metrics.noise,
        metrics.contrast,
        metrics.brightness,
        metrics.width,
        metrics.height,
        metrics.skew,
    )

    return metrics
