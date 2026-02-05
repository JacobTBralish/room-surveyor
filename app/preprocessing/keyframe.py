"""Keyframe selection and management"""

from dataclasses import dataclass
from typing import Optional, List
import numpy as np


@dataclass
class KeyFrame:
    """Key frame data structure"""
    image: np.ndarray  # Image data (H, W, C)
    frame_id: int  # Frame identifier
    quality_score: float  # Quality score (0-100)
    focal_length: Optional[float] = None  # Focal length from EXIF
    timestamp: Optional[float] = None  # Timestamp for video frames
    metadata: Optional[dict] = None  # Additional metadata

    def __repr__(self) -> str:
        h, w = self.image.shape[:2]
        return (
            f"KeyFrame(id={self.frame_id}, quality={self.quality_score:.2f}, "
            f"size={w}x{h}, focal_length={self.focal_length})"
        )

    def __eq__(self, other) -> bool:
        """Compare by frame_id to avoid numpy array comparison issues"""
        if not isinstance(other, KeyFrame):
            return False
        return self.frame_id == other.frame_id

    def __hash__(self) -> int:
        """Hash by frame_id"""
        return hash(self.frame_id)


def select_keyframes(
    frames: List[KeyFrame],
    target_count: int,
    min_quality: float = 50.0,
    diversity_weight: float = 0.3
) -> List[KeyFrame]:
    """
    Select best keyframes based on quality and diversity

    Args:
        frames: List of candidate frames
        target_count: Target number of keyframes to select
        min_quality: Minimum quality threshold
        diversity_weight: Weight for diversity vs quality (0-1)

    Returns:
        Selected keyframes
    """
    # Filter by minimum quality
    valid_frames = [f for f in frames if f.quality_score >= min_quality]

    if not valid_frames:
        # If no frames meet quality threshold, take best available
        valid_frames = sorted(frames, key=lambda f: f.quality_score, reverse=True)

    if len(valid_frames) <= target_count:
        return valid_frames

    # Sort by quality
    sorted_frames = sorted(valid_frames, key=lambda f: f.quality_score, reverse=True)

    # Always include highest quality frame
    selected = [sorted_frames[0]]
    remaining = sorted_frames[1:]

    # Select remaining frames balancing quality and diversity
    while len(selected) < target_count and remaining:
        best_frame = None
        best_score = -1

        for candidate in remaining:
            # Calculate diversity score (average difference from selected frames)
            if len(selected) > 0:
                diversity = np.mean([
                    _frame_difference(candidate.image, sel.image)
                    for sel in selected
                ])
            else:
                diversity = 1.0

            # Combined score
            quality_norm = candidate.quality_score / 100.0
            combined_score = (
                (1 - diversity_weight) * quality_norm +
                diversity_weight * diversity
            )

            if combined_score > best_score:
                best_score = combined_score
                best_frame = candidate

        if best_frame:
            selected.append(best_frame)
            remaining.remove(best_frame)

    return selected


def _frame_difference(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculate difference between two frames

    Args:
        img1: First image
        img2: Second image

    Returns:
        Normalized difference score (0-1)
    """
    # Resize to same size if different
    if img1.shape != img2.shape:
        import cv2
        h, w = min(img1.shape[0], img2.shape[0]), min(img1.shape[1], img2.shape[1])
        img1 = cv2.resize(img1, (w, h))
        img2 = cv2.resize(img2, (w, h))

    # Calculate normalized difference
    diff = np.abs(img1.astype(float) - img2.astype(float))
    return np.mean(diff) / 255.0
