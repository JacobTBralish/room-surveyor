"""Depth estimation processing"""

from typing import List, Dict, Any
import numpy as np

from app.preprocessing.keyframe import KeyFrame
from app.models.model_manager import get_model_manager
from app.utils.logging import get_logger

logger = get_logger("processing.depth")


def estimate_depth_maps(keyframes: List[KeyFrame]) -> List[Dict[str, Any]]:
    """
    Estimate depth maps for keyframes

    Args:
        keyframes: List of keyframes

    Returns:
        List of depth map data
    """
    logger.info(f"Estimating depth for {len(keyframes)} keyframes")

    # Get depth model
    model_manager = get_model_manager()
    depth_model = model_manager.get_model("depth")

    depth_data = []

    for i, keyframe in enumerate(keyframes):
        logger.info(f"Processing keyframe {i+1}/{len(keyframes)}")

        # Estimate depth
        depth_map = depth_model.predict(keyframe.image)

        # Store depth data with metric estimates
        depth_info = {
            "frame_id": keyframe.frame_id,
            "depth_map": depth_map,
            "depth_stats": {
                "min_m": float(depth_map.min()),
                "max_m": float(depth_map.max()),
                "mean_m": float(depth_map.mean()),
                "median_m": float(np.median(depth_map)),
                "std_m": float(depth_map.std())
            }
        }

        logger.info(f"  Depth range: {depth_info['depth_stats']['min_m']:.2f}m - {depth_info['depth_stats']['max_m']:.2f}m")

        depth_data.append(depth_info)

    logger.info(f"Completed depth estimation for {len(depth_data)} frames")

    return depth_data
