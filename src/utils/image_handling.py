from PIL import Image
import numpy as np
import cv2
from src.utils.logger import get_logger

"""
Helper functions for converting PIL Images to NumPy arrays and back.
"""

logger = get_logger(__name__)

def pil_to_np(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to a 2D NumPy array.
    
    Args:
        pil_image (Image.Image): PIL Image.
    
    Returns:
        np.ndarray: Grayscale NumPy array. 
    """
    img = np.array(pil_image)

    return img


def np_to_pil(array: np.ndarray) -> Image.Image:
    """
    Convert a 2D NumPy array to a PIL image.

    Args:
        array (np.ndarray): NumPy array of Image. 
    
    Returns: 
        Image.Image: PIL Image.

    """
    return Image.fromarray(array)


def ensure_grayscale(array: np.ndarray) -> np.ndarray:
    """
    Convert a 2D NumPy array to a PIL image.

    Args:
        array (np.ndarray): NumPy array of Image. 
    
    Returns: 
        Image.Image: PIL Image.

    """
    if array.ndim == 2:
        return array

    logger.warning("Current image is not in grayscale; will be automatically applied.")
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def ensure_three_channel(array: np.ndarray) -> np.ndarray:
    """
    Ensure an image array is represented as `H x W x 3`.

    Args:
        array (np.ndarray): Image array in grayscale or color format.

    Returns:
        np.ndarray: 3-channel image array.
    """
    if array.ndim == 2:
        return np.stack([array, array, array], axis=-1)

    if array.ndim == 3 and array.shape[2] == 1:
        return np.repeat(array, 3, axis=2)

    if array.ndim == 3 and array.shape[2] == 3:
        return array

    if array.ndim == 3 and array.shape[2] > 3:
        return array[:, :, :3]

    return array
