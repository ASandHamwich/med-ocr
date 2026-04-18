from PIL import Image
import numpy as np
import cv2

"""
Helper functions for converting PIL Images to Grayscaled NumPy arrays and back.
"""

def pil_to_gray_np(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to a 2D grayscale NumPy array.
    
    Args:
        pil_image (Image.Image): PIL Image.
    
    Returns:
        np.ndarray: Grayscale NumPy array. 
    """
    img = np.array(pil_image)
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def gray_np_to_pil(gray: np.ndarray) -> Image.Image:
    """
    Convert a 2D grayscale NumPy array to a PIL image.

    Args:
        gray (np.ndarray): NumPy array of grayscaled Image. 
    
    Returns: 
        Image.Image: PIL Image.

    """
    return Image.fromarray(gray)