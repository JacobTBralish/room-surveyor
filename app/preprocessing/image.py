"""Image loading, validation, and EXIF extraction"""

import base64
import io
from typing import Optional, Dict, Any, List
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import cv2

from app.preprocessing.keyframe import KeyFrame
from app.preprocessing.quality import assess_image_quality
from app.core.exceptions import InvalidInputError, QualityCheckError
from app.utils.logging import get_logger

logger = get_logger("preprocessing.image")


def decode_base64_image(image_data: str, image_format: str) -> np.ndarray:
    """
    Decode base64 encoded image

    Args:
        image_data: Base64 encoded image data
        image_format: Image format (jpeg, png, etc.)

    Returns:
        Image as numpy array (H, W, C) in BGR format

    Raises:
        InvalidInputError: If image cannot be decoded
    """
    try:
        # Decode base64
        image_bytes = base64.b64decode(image_data)

        # Load with PIL
        pil_image = Image.open(io.BytesIO(image_bytes))

        # Convert to RGB if needed
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        # Convert to numpy array
        image_np = np.array(pil_image)

        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        return image_bgr

    except Exception as e:
        logger.error(f"Failed to decode image: {str(e)}")
        raise InvalidInputError(f"Failed to decode image: {str(e)}")


def extract_exif_data(image_bytes: bytes) -> Dict[str, Any]:
    """
    Extract EXIF data from image

    Args:
        image_bytes: Image bytes

    Returns:
        EXIF data dictionary
    """
    try:
        pil_image = Image.open(io.BytesIO(image_bytes))
        exif_data = {}

        if hasattr(pil_image, '_getexif'):
            exif = pil_image._getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    exif_data[tag] = value

        return exif_data

    except Exception as e:
        logger.warning(f"Failed to extract EXIF data: {str(e)}")
        return {}


def extract_focal_length(exif_data: Dict[str, Any]) -> Optional[float]:
    """
    Extract focal length from EXIF data

    Args:
        exif_data: EXIF data dictionary

    Returns:
        Focal length in mm, or None if not available
    """
    # Try to get focal length
    focal_length = exif_data.get('FocalLength')
    if focal_length:
        if isinstance(focal_length, tuple):
            # Handle fractional representation
            return float(focal_length[0]) / float(focal_length[1])
        return float(focal_length)

    # Try 35mm equivalent focal length
    focal_length_35mm = exif_data.get('FocalLengthIn35mmFilm')
    if focal_length_35mm:
        return float(focal_length_35mm)

    return None


def validate_image(image: np.ndarray, min_size: int = 640) -> bool:
    """
    Validate image meets minimum requirements

    Args:
        image: Input image
        min_size: Minimum dimension size

    Returns:
        True if valid

    Raises:
        InvalidInputError: If image is invalid
    """
    if image is None or image.size == 0:
        raise InvalidInputError("Empty image")

    h, w = image.shape[:2]

    if h < min_size or w < min_size:
        raise InvalidInputError(
            f"Image too small: {w}x{h}. Minimum size is {min_size}x{min_size}"
        )

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise InvalidInputError(
            f"Invalid image format: expected 3 channels, got {image.shape}"
        )

    return True


def resize_image(image: np.ndarray, max_size: int = 1920) -> np.ndarray:
    """
    Resize image if it exceeds maximum size

    Args:
        image: Input image
        max_size: Maximum dimension size

    Returns:
        Resized image
    """
    h, w = image.shape[:2]

    if h <= max_size and w <= max_size:
        return image

    # Calculate scaling factor
    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    logger.info(f"Resized image from {w}x{h} to {new_w}x{new_h}")

    return resized


def process_images(
    image_inputs: List[Dict[str, str]],
    max_size: int = 1920,
    min_quality: float = 30.0
) -> List[KeyFrame]:
    """
    Process input images into keyframes

    Args:
        image_inputs: List of image input dictionaries with 'data' and 'format'
        max_size: Maximum image dimension
        min_quality: Minimum quality threshold

    Returns:
        List of processed keyframes

    Raises:
        InvalidInputError: If no valid images
        QualityCheckError: If all images fail quality check
    """
    keyframes = []
    warnings = []

    for idx, image_input in enumerate(image_inputs):
        try:
            # Decode image
            image = decode_base64_image(image_input['data'], image_input['format'])

            # Validate image
            validate_image(image)

            # Resize if needed
            image = resize_image(image, max_size)

            # Assess quality
            quality_info = assess_image_quality(image)

            if quality_info['quality_score'] < min_quality:
                warnings.append(
                    f"Image {idx} has low quality score: {quality_info['quality_score']:.1f}"
                )

            # Extract EXIF data
            image_bytes = base64.b64decode(image_input['data'])
            exif_data = extract_exif_data(image_bytes)
            focal_length = extract_focal_length(exif_data)

            # Create keyframe
            keyframe = KeyFrame(
                image=image,
                frame_id=idx,
                quality_score=quality_info['quality_score'],
                focal_length=focal_length,
                metadata={
                    'blur_score': quality_info['blur_score'],
                    'brightness': quality_info['brightness'],
                    'contrast': quality_info['contrast'],
                    'exif': exif_data
                }
            )

            keyframes.append(keyframe)
            logger.info(f"Processed image {idx}: quality={quality_info['quality_score']:.1f}")

        except Exception as e:
            logger.error(f"Failed to process image {idx}: {str(e)}")
            warnings.append(f"Failed to process image {idx}: {str(e)}")

    if not keyframes:
        raise InvalidInputError("No valid images could be processed")

    # Check if we have enough acceptable quality frames
    acceptable_frames = [kf for kf in keyframes if kf.quality_score >= min_quality]
    if not acceptable_frames:
        raise QualityCheckError(
            f"All images failed quality check (threshold: {min_quality}). "
            f"Please provide higher quality images with better focus and lighting."
        )

    if warnings:
        logger.warning(f"Image processing warnings: {warnings}")

    return keyframes
