from dataclasses import dataclass
import cv2
from PIL import Image

from src.utils.image_handling import pil_to_np, ensure_grayscale
from src.preprocessing.image_preprocessing import DeskewStage


@dataclass
class PageQualityMetrics:
    blur_score: float
    noise: float
    contrast: float
    brightness: float
    width: int
    height: int
    skew: float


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
    gray = ensure_grayscale(pil_to_np(image))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(laplacian.var())
    noise = float(laplacian.std())
    contrast = float(gray.std())
    brightness = float(gray.mean())
    skew = float(DeskewStage.compute_skew_angle(gray))

    return PageQualityMetrics(
        blur_score=blur_score,
        noise=noise,
        contrast=contrast,
        brightness=brightness,
        width=image.size[0],
        height=image.size[1],
        skew=skew,
    )
