"""Image quality assessment"""

import cv2
import numpy as np
from typing import Dict, Any

from app.utils.logging import get_logger

logger = get_logger("preprocessing.quality")


def assess_image_quality(image: np.ndarray) -> Dict[str, Any]:
    """
    Assess image quality

    Args:
        image: Input image (H, W, C)

    Returns:
        Quality metrics dictionary
    """
    # Calculate blur score using Laplacian variance
    blur_score = calculate_blur_score(image)

    # Calculate brightness
    brightness = calculate_brightness(image)

    # Calculate contrast
    contrast = calculate_contrast(image)

    # Overall quality score (0-100)
    quality_score = (
        0.5 * blur_score +
        0.3 * brightness +
        0.2 * contrast
    )

    return {
        "quality_score": quality_score,
        "blur_score": blur_score,
        "brightness": brightness,
        "contrast": contrast,
        "is_acceptable": quality_score >= 50.0
    }


def calculate_blur_score(image: np.ndarray) -> float:
    """
    Calculate blur score using Laplacian variance

    Args:
        image: Input image

    Returns:
        Blur score (0-100, higher is sharper)
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Calculate Laplacian variance
    # Laplacian is a math technique that detects edges/sharp transition in an image.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()

    # Normalize to 0-100 scale (empirically determined thresholds)
    # Variance > 500 is very sharp, < 100 is very blurry
    if variance >= 500:
        score = 100.0
    elif variance <= 100:
        score = 0.0
    else:
        score = (variance - 100) / 400 * 100

    return min(100.0, max(0.0, score))


def calculate_brightness(image: np.ndarray) -> float:
    """
    Calculate brightness score

    Args:
        image: Input image

    Returns:
        Brightness score (0-100)
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Calculate mean brightness
    mean_brightness = np.mean(gray)

    # Optimal brightness is around 128 (middle gray)
    # Score decreases as it moves away from optimal
    diff = abs(mean_brightness - 128)
    score = 100 - (diff / 128 * 100)

    return max(0.0, score)


def calculate_contrast(image: np.ndarray) -> float:
    """
    Calculate contrast score

    Args:
        image: Input image

    Returns:
        Contrast score (0-100)
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Calculate standard deviation as measure of contrast
    std_dev = np.std(gray)

    # Normalize to 0-100 scale
    # std_dev > 50 is high contrast, < 20 is low contrast
    if std_dev >= 50:
        score = 100.0
    elif std_dev <= 20:
        score = 0.0
    else:
        score = (std_dev - 20) / 30 * 100

    return min(100.0, max(0.0, score))


def check_exposure(image: np.ndarray) -> Dict[str, Any]:
    """
    Check if image is over or under exposed

    Args:
        image: Input image

    Returns:
        Exposure information
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Calculate histogram
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

    # Check for overexposure (too many bright pixels)
    bright_pixels = np.sum(hist[240:]) / gray.size
    overexposed = bright_pixels > 0.05  # More than 5% very bright

    # Check for underexposure (too many dark pixels)
    dark_pixels = np.sum(hist[:16]) / gray.size
    underexposed = dark_pixels > 0.05  # More than 5% very dark

    return {
        "overexposed": overexposed,
        "underexposed": underexposed,
        "bright_pixel_ratio": bright_pixels,
        "dark_pixel_ratio": dark_pixels
    }
