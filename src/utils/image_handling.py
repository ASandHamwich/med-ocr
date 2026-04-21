"""Helper functions for converting and normalizing image arrays."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src.utils.logger import get_logger

logger = get_logger(__name__)


def pil_to_np(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image into a NumPy array.

    Args:
        pil_image (Image.Image): Source PIL image.

    Returns:
        np.ndarray: Image array with shape depending on source mode.
    """
    return np.array(pil_image)


def np_to_pil(array: np.ndarray) -> Image.Image:
    """
    Convert a NumPy image array into a PIL image.

    Args:
        array (np.ndarray): Image array.

    Returns:
        Image.Image: PIL image view of the array.
    """
    return Image.fromarray(array)


def ensure_grayscale(array: np.ndarray) -> np.ndarray:
    """
    Ensure an image array is represented in grayscale (`H x W`).

    Args:
        array (np.ndarray): Image array in grayscale or color format.

    Returns:
        np.ndarray: Grayscale image array.
    """
    if array.ndim == 2:
        return array

    logger.warning("Current image is not in grayscale; will be automatically applied.")
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def ensure_three_channel(array: np.ndarray) -> np.ndarray:
    """
    Ensure an image array is represented as `H x W x 3`.

    Args:
        array (np.ndarray): Image array in grayscale, single-channel, RGB, or RGBA-like format.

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
