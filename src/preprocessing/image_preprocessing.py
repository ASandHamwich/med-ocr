from dataclasses import dataclass, field
import cv2
import numpy as np
from PIL import Image
from abc import ABC, abstractmethod
from utils.image_handling import pil_to_gray_np, gray_np_to_pil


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
        metadata = PreprocessMetadata(steps_applied=[])

        for stage in self.stages:
            image = stage.apply(image, metadata)

        return image, metadata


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
        gray = pil_to_gray_np(image)
        metadata.steps_applied.append(self.name)
        return gray_np_to_pil(gray)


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
        gray = pil_to_gray_np(image)
        gray = self.enhance_contrast(gray)
        metadata.steps_applied.append(self.name)
        return gray_np_to_pil(gray)

    @staticmethod
    def enhance_contrast(gray: np.ndarray) -> np.ndarray:
        """
        Improves local contrast using CLAHE.
        
        Args:
            gray: Grayscale image in NumPy array.
            
        Returns:
            np.ndarray: Image with enhanced contrast in NumPy array.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)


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
        gray = pil_to_gray_np(image)
        gray = self.light_denoise(gray)
        metadata.steps_applied.append(self.name)
        return gray_np_to_pil(gray)

    @staticmethod
    def light_denoise(gray: np.ndarray) -> np.ndarray:
        """
        Reduce high-frequency noise with a small Gaussian blur kernel.
        
        Args: 
            gray (np.ndarray): Grayscale image in NumPy array. 
        
        Returns:
            np.ndarray: Denoised grayscale image in NumPy array.
        """
        return cv2.GaussianBlur(gray, (3, 3), 0)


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
            Image.Image: Grayscaled image. 
        """
        gray = pil_to_gray_np(image)
        angle = self.compute_skew_angle(gray)
        metadata.skew_angle = angle

        if abs(angle) > self.threshold:
            gray = self.deskew_gray_image(gray, angle)
            metadata.steps_applied.append(self.name)

        return gray_np_to_pil(gray)

    @staticmethod
    def compute_skew_angle(gray: np.ndarray) -> float:
        """
        Estimate document skew angle in degrees from foreground text pixels.
        
        Args:
            gray (np.ndarray): Grayscale image in NumPy.
        
        Returns:
            float: Computed angle. 
        """
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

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
    def deskew_gray_image(gray: np.ndarray, angle: float) -> np.ndarray:
        """
        Rotate a grayscale image by the provided angle while preserving size.
        
        Args:
            gray (np.ndarray): Grayscale image in NumPy.
            angle (float): Angle of skew.

        Returns:
            np.ndarray: Deskewed grayscale image in NumPy array. 
        """
        h, w = gray.shape[:2]
        center = (w // 2, h // 2)

        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray,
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
        Binarize a grayscale image and record this stage in metadata.
        
        Args:
            image (Image.Image): PIL Image. 
            metadata (PreprocessMetadata): Image metadata for preprocessing steps taken.
        
        Returns:
            Image.Image: Binarized image.
        """
        gray = pil_to_gray_np(image)
        gray = self.binarize_adaptive(gray)
        metadata.steps_applied.append(self.name)
        return gray_np_to_pil(gray)

    @staticmethod
    def binarize_adaptive(gray: np.ndarray) -> np.ndarray:
        """
        Apply adaptive Gaussian thresholding to produce a binary image.
        
        Args:
            gray (np.ndarray): Grayscale image in NumPy.
        
        Returns:
            np.ndarray: Binarized grayscale image in NumPy array. 
        """
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            15,
        )