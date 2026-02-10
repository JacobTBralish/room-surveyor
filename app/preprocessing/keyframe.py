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
    # Filter by minimum quality (reject only truly unusable frames)
    valid_frames = [f for f in frames if f.quality_score >= min_quality]

    if not valid_frames:
        # If no frames meet quality threshold, take best available
        valid_frames = sorted(frames, key=lambda f: f.quality_score, reverse=True)

    if len(valid_frames) <= target_count:
        return valid_frames

    # Uniform temporal spacing for full angular coverage.
    # For rotate-in-place videos, evenly-spaced frame indices guarantee
    # uniform angular coverage rather than clustering in high-texture regions.
    step = len(valid_frames) / target_count
    selected = [valid_frames[int(i * step)] for i in range(target_count)]

    return selected


