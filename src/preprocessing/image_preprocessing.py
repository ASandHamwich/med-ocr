"""Reusable image preprocessing stages for OCR pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from src.utils.image_handling import ensure_grayscale, np_to_pil, pil_to_np


@dataclass
class PreprocessMetadata:
    """Metadata captured while applying preprocessing stages to a page."""

    steps_applied: list[str] = field(default_factory=list)
    skew_angle: float = 0.0


class PreprocessingStage(ABC):
    """Base contract for one preprocessing stage."""

    name: str

    @abstractmethod
    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Apply one preprocessing stage and update metadata in place.

        Args:
            image (Image.Image): Input image for this stage.
            metadata (PreprocessMetadata): Mutable run metadata.

        Returns:
            Image.Image: Processed image after this stage.
        """
        ...


class ImagePreprocessor:
    """Run an ordered list of preprocessing stages over one or more pages."""

    def __init__(self, stages: list[PreprocessingStage]) -> None:
        self.stages = stages

    def run_page(self, image: Image.Image) -> tuple[Image.Image, PreprocessMetadata]:
        """
        Run configured stages on one page and return image plus metadata.

        Args:
            image (Image.Image): Input page image.

        Returns:
            tuple[Image.Image, PreprocessMetadata]: Processed page and stage metadata.
        """
        metadata = PreprocessMetadata()
        for stage in self.stages:
            image = stage.apply(image, metadata)

        return image, metadata

    def run_pages(
        self,
        pages: list[Image.Image],
    ) -> tuple[list[Image.Image], list[PreprocessMetadata]]:
        """
        Run configured stages on multiple pages.

        Args:
            pages (list[Image.Image]): Input page images.

        Returns:
            tuple[list[Image.Image], list[PreprocessMetadata]]: Processed pages and
            per-page metadata in the same order.
        """
        processed_pages: list[Image.Image] = []
        metadata_list: list[PreprocessMetadata] = []

        for page in pages:
            processed, metadata = self.run_page(page)
            processed_pages.append(processed)
            metadata_list.append(metadata)

        return processed_pages, metadata_list


class GrayscaleStage(PreprocessingStage):
    """Convert image into grayscale."""

    name = "grayscale"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Convert an image to grayscale and record the applied stage.

        Args:
            image (Image.Image): Input image.
            metadata (PreprocessMetadata): Mutable preprocessing metadata.

        Returns:
            Image.Image: Grayscale image.
        """
        array = pil_to_np(image)
        array = self.image_to_grayscale(array)
        metadata.steps_applied.append(self.name)
        return np_to_pil(array)

    @staticmethod
    def image_to_grayscale(array: np.ndarray) -> np.ndarray:
        """
        Convert an RGB-like numpy image into single-channel grayscale.

        Args:
            array (np.ndarray): Input numpy image.

        Returns:
            np.ndarray: Grayscale image array.
        """
        if array.ndim == 2:
            return array
        return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


class ContrastStage(PreprocessingStage):
    """Improve local contrast using CLAHE."""

    name = "contrast"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Enhance local contrast on a grayscale version of the input image.

        Args:
            image (Image.Image): Input image.
            metadata (PreprocessMetadata): Mutable preprocessing metadata.

        Returns:
            Image.Image: Contrast-enhanced image.
        """
        array = pil_to_np(image)
        array = ensure_grayscale(array)
        array = self.enhance_contrast(array)
        metadata.steps_applied.append(self.name)
        return np_to_pil(array)

    @staticmethod
    def enhance_contrast(array: np.ndarray) -> np.ndarray:
        """
        Improve local contrast using CLAHE.

        Args:
            array (np.ndarray): Grayscale image array.

        Returns:
            np.ndarray: Contrast-enhanced image array.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(array)


class DenoiseStage(PreprocessingStage):
    """Apply mild denoising to reduce high-frequency speckle noise."""

    name = "denoise"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Apply mild denoising and record the stage if executed.

        Args:
            image (Image.Image): Input image.
            metadata (PreprocessMetadata): Mutable preprocessing metadata.

        Returns:
            Image.Image: Denoised image.
        """
        array = pil_to_np(image)
        array = ensure_grayscale(array)
        array = self.light_denoise(array)
        metadata.steps_applied.append(self.name)
        return np_to_pil(array)

    @staticmethod
    def light_denoise(array: np.ndarray) -> np.ndarray:
        """
        Reduce high-frequency noise with a small Gaussian blur kernel.

        Args:
            array (np.ndarray): Grayscale image array.

        Returns:
            np.ndarray: Denoised image array.
        """
        return cv2.GaussianBlur(array, (3, 3), 0)


class DeskewStage(PreprocessingStage):
    """Estimate skew angle and rotate when skew exceeds configured threshold."""

    name = "deskew"

    def __init__(self, threshold: float = 2.0) -> None:
        self.threshold = threshold

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Estimate page skew and rotate only when it exceeds the threshold.

        Args:
            image (Image.Image): Input image.
            metadata (PreprocessMetadata): Mutable preprocessing metadata.

        Returns:
            Image.Image: Deskewed image when threshold condition is met.
        """
        array = pil_to_np(image)
        array = ensure_grayscale(array)
        angle = self.compute_skew_angle(array)
        metadata.skew_angle = angle

        if abs(angle) > self.threshold:
            array = self.deskew_image(array, angle)
            metadata.steps_applied.append(self.name)

        return np_to_pil(array)

    @staticmethod
    def compute_skew_angle(array: np.ndarray) -> float:
        """
        Estimate document skew angle in degrees from foreground text pixels.

        Args:
            array (np.ndarray): Grayscale image array.

        Returns:
            float: Computed skew angle.
        """
        _, thresh = cv2.threshold(
            array,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) == 0:
            return 0.0

        rect = cv2.minAreaRect(coords)
        angle = rect[-1]

        if angle < -45:
            angle = 90 + angle
        elif angle > 45:
            angle = angle - 90

        if abs(angle) > 45:
            angle = 0.0

        return float(angle)

    @staticmethod
    def deskew_image(array: np.ndarray, angle: float) -> np.ndarray:
        """
        Rotate an image by the provided angle while preserving size.

        Args:
            array (np.ndarray): Image array.
            angle (float): Estimated skew angle.

        Returns:
            np.ndarray: Deskewed image array.
        """
        height, width = array.shape[:2]
        center = (width // 2, height // 2)

        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            array,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )


class BinarizeStage(PreprocessingStage):
    """Binarize image with adaptive Gaussian thresholding."""

    name = "binarize"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Binarize an image and record this stage in metadata.

        Args:
            image (Image.Image): Input image.
            metadata (PreprocessMetadata): Mutable preprocessing metadata.

        Returns:
            Image.Image: Binarized image.
        """
        array = pil_to_np(image)
        array = ensure_grayscale(array)
        array = self.binarize_adaptive(array)
        metadata.steps_applied.append(self.name)
        return np_to_pil(array)

    @staticmethod
    def binarize_adaptive(array: np.ndarray) -> np.ndarray:
        """
        Apply adaptive Gaussian thresholding to produce a binary image.

        Args:
            array (np.ndarray): Grayscale image array.

        Returns:
            np.ndarray: Binarized image array.
        """
        return cv2.adaptiveThreshold(
            array,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            15,
        )
