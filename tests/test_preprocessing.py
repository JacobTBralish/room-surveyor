"""Unit tests for preprocessing module"""

import pytest
import numpy as np
from app.preprocessing.keyframe import KeyFrame, select_keyframes
from app.preprocessing.quality import (
    assess_image_quality,
    calculate_blur_score,
    calculate_brightness,
    calculate_contrast
)


def create_test_image(size=(480, 640, 3), noise_level=0.1):
    """Create a test image"""
    image = np.random.rand(*size) * 255
    image = image.astype(np.uint8)
    return image


def test_keyframe_creation():
    """Test KeyFrame creation"""
    image = create_test_image()

    keyframe = KeyFrame(
        image=image,
        frame_id=0,
        quality_score=75.0,
        focal_length=50.0
    )

    assert keyframe.frame_id == 0
    assert keyframe.quality_score == 75.0
    assert keyframe.focal_length == 50.0
    assert keyframe.image.shape == (480, 640, 3)


def test_select_keyframes():
    """Test keyframe selection"""
    # Create test frames with varying quality
    frames = []
    for i in range(10):
        image = create_test_image()
        quality = 50.0 + i * 5.0  # Quality from 50 to 95

        frames.append(KeyFrame(
            image=image,
            frame_id=i,
            quality_score=quality
        ))

    # Select 5 keyframes
    selected = select_keyframes(frames, target_count=5, min_quality=50.0)

    assert len(selected) == 5
    # Should include highest quality frame
    assert any(f.frame_id == 9 for f in selected)


def test_blur_score():
    """Test blur score calculation"""
    # Sharp image (high variance edges)
    sharp_image = np.zeros((100, 100), dtype=np.uint8)
    sharp_image[:, :50] = 255  # Sharp edge

    sharp_score = calculate_blur_score(sharp_image)
    assert sharp_score > 50.0

    # Blurry image (low variance)
    blurry_image = np.ones((100, 100), dtype=np.uint8) * 128

    blurry_score = calculate_blur_score(blurry_image)
    assert blurry_score < sharp_score


def test_brightness():
    """Test brightness calculation"""
    # Bright image
    bright_image = np.ones((100, 100), dtype=np.uint8) * 200
    bright_score = calculate_brightness(bright_image)

    # Dark image
    dark_image = np.ones((100, 100), dtype=np.uint8) * 50
    dark_score = calculate_brightness(dark_image)

    # Medium brightness (optimal)
    medium_image = np.ones((100, 100), dtype=np.uint8) * 128
    medium_score = calculate_brightness(medium_image)

    # Medium should have highest score
    assert medium_score > bright_score
    assert medium_score > dark_score


def test_contrast():
    """Test contrast calculation"""
    # High contrast image
    high_contrast = np.zeros((100, 100), dtype=np.uint8)
    high_contrast[:50, :] = 255

    high_score = calculate_contrast(high_contrast)

    # Low contrast image
    low_contrast = np.ones((100, 100), dtype=np.uint8) * 128

    low_score = calculate_contrast(low_contrast)

    assert high_score > low_score


def test_assess_image_quality():
    """Test overall quality assessment"""
    image = create_test_image()

    quality = assess_image_quality(image)

    assert 'quality_score' in quality
    assert 'blur_score' in quality
    assert 'brightness' in quality
    assert 'contrast' in quality
    assert 'is_acceptable' in quality

    assert 0 <= quality['quality_score'] <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
