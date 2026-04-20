from dataclasses import dataclass
import cv2
from PIL import Image

from src.utils.image_handling import pil_to_np
from src.preprocessing.image_preprocessing import DeskewStage, GrayscaleStage
from src.utils.logger import get_logger


@dataclass
class PageQualityMetrics:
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
    Function to explore the input page quality.

    This function checks for
    - Blur
    - Noise
    - Contrast
    - Brightness
    - Dimensions
    - Skew

    Args:
        image (Image.Image): Page to explore, in PIL Image.

    Returns:
        PageQualityMetrics: Dataclass of page quality metrics.

    """

    logger.info("Performing quality check on image...")
    # Setting to grayscale for quality checking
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

    logger.info(f"""Image Metrics -- | Blur: {metrics.blur_score} | Noise: {metrics.noise} | Contrast: {metrics.contrast} | Brightness: {metrics.brightness} | Width: {metrics.width} | Height: {metrics.height} | Skew: {metrics.skew} |""")

    return metrics
