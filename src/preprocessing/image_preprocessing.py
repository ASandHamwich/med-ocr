from dataclasses import dataclass, field
import cv2
import numpy as np
from PIL import Image
from abc import ABC, abstractmethod
from src.utils.image_handling import pil_to_np, np_to_pil, ensure_grayscale


@dataclass
class PreprocessMetadata:
    steps_applied: list[str] = field(default_factory=list)
    skew_angle: float = 0.0


# Base Class
class PreprocessingStage(ABC):
    name: str

    @abstractmethod
    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Apply one preprocessing stage and update metadata in place.
        """
        pass


class ImagePreprocessor:
    def __init__(self, stages: list[PreprocessingStage]):
        self.stages = stages

    def run_page(self, image: Image.Image) -> tuple[Image.Image, PreprocessMetadata]:
        """
        Run all configured stages on one page and return image plus metadata.
        
        Args:
            image (Image.Image): Image in PIL format. 

        Returns:
            tuple[Image.Image, PreprocessMetadata]: Preprocessed Image with metadata.
        """
        metadata = PreprocessMetadata()

        for stage in self.stages:
            image = stage.apply(image, metadata)

        return image, metadata

    def run_pages(
        self, pages: list[Image.Image]
    ) -> tuple[list[Image.Image], list[PreprocessMetadata]]:
        """
        Run all configured stages on multiple pages and return images plus metadata.
        
        Args:
            pages (list[Image.Image]): List of Images in PIL format. 

        Returns:
            tuple[list[Image.Image], list[PreprocessMetadata]]: Lists of preprocessed Images with metadata.
        """

        processed_pages = []
        metadata_list = []

        for page in pages:
            processed, metadata = self.run_page(page)
            processed_pages.append(processed)
            metadata_list.append(metadata)

        return processed_pages, metadata_list


# Stages
class GrayscaleStage(PreprocessingStage):
    name = "grayscale"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Convert an image to grayscale and record the applied stage name.

        Args:
            image (Image.Image): PIL Image. 
            metadata (PreprocessMetadata): Image metadata for preprocessing steps taken.
        
        Returns:
            Image.Image: Grayscaled image. 

        """
        array = pil_to_np(image)
        array = self.image_to_grayscale(array)
        metadata.steps_applied.append(self.name)
        return np_to_pil(array)

    @staticmethod
    def image_to_grayscale(array: np.ndarray) -> np.ndarray:
        """
        Converts a PIL image into grayscale.

        Args:
            array (np.ndarray): Image in NumPy array. 
        
        Returns:
            np.ndarray: NumPy image in grayscale. 
        """
        if array.ndim == 2:
            return array
        return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)



class ContrastStage(PreprocessingStage):
    name = "contrast"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Enhance local contrast on a grayscale version of the input image.

        Args:
            image (Image.Image): PIL Image. 
            metadata (PreprocessMetadata): Image metadata for preprocessing steps taken.
        
        Returns:
            Image.Image: Image with enhanced contrast.
        """
        array = pil_to_np(image)
        array = ensure_grayscale(array)
        array = self.enhance_contrast(array)
        metadata.steps_applied.append(self.name)
        return np_to_pil(array)

    @staticmethod
    def enhance_contrast(array: np.ndarray) -> np.ndarray:
        """
        Improves local contrast using CLAHE.
        
        Args:
            array: Image in NumPy array.
            
        Returns:
            np.ndarray: Image with enhanced contrast in NumPy array.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(array)


class DenoiseStage(PreprocessingStage):
    name = "denoise"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Apply mild denoising and record the stage if executed.
        
        Args:
            image (Image.Image): PIL Image. 
            metadata (PreprocessMetadata): Image metadata for preprocessing steps taken.
        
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
            array (np.ndarray): Image in NumPy array. 
        
        Returns:
            np.ndarray: Denoised image in NumPy array.
        """
        return cv2.GaussianBlur(array, (3, 3), 0)


class DeskewStage(PreprocessingStage):
    name = "deskew"

    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Estimate page skew and rotate only when it exceeds the threshold.
        
        Args:
            image (Image.Image): PIL Image. 
            metadata (PreprocessMetadata): Image metadata for preprocessing steps taken.
        
        Returns:
            Image.Image: Deskewed image. 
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
            array (np.ndarray): Image in NumPy array.
        
        Returns:
            float: Computed angle. 
        """
        _, thresh = cv2.threshold(array, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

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
            array (np.ndarray): Image in NumPy array.
            angle (float): Angle of skew.

        Returns:
            np.ndarray: Deskewed image in NumPy array. 
        """
        h, w = array.shape[:2]
        center = (w // 2, h // 2)

        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            array,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated


class BinarizeStage(PreprocessingStage):
    name = "binarize"

    def apply(self, image: Image.Image, metadata: PreprocessMetadata) -> Image.Image:
        """
        Binarize an image and record this stage in metadata.
        
        Args:
            image (Image.Image): PIL Image. 
            metadata (PreprocessMetadata): Image metadata for preprocessing steps taken.
        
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
            array (np.ndarray): Image in NumPy array.
        
        Returns:
            np.ndarray: Binarized image in NumPy array. 
        """
        return cv2.adaptiveThreshold(
            array,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            15,
        )
