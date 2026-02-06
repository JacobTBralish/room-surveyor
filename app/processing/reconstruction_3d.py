"""3D reconstruction processing"""

from typing import List, Dict, Any, Optional
import numpy as np

from app.config.object_priors import DEFAULT_FOCAL_LENGTH_FACTOR
from app.preprocessing.keyframe import KeyFrame
from app.models.model_manager import get_model_manager
from app.utils.logging import get_logger

logger = get_logger("processing.reconstruction")


def reconstruct_3d(
    keyframes: List[KeyFrame],
    depth_data: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Reconstruct 3D structure from keyframes

    Args:
        keyframes: List of keyframes
        depth_data: Depth map data

    Returns:
        3D reconstruction data
    """
    logger.info(f"Reconstructing 3D structure from {len(keyframes)} keyframes")

    # Get reconstruction model
    model_manager = get_model_manager()
    reconstructor = model_manager.get_model("reconstruction")

    # Extract focal lengths
    focal_lengths = []
    for keyframe in keyframes:
        if keyframe.focal_length:
            # Convert mm to pixels (approximate)
            focal_px = keyframe.focal_length * keyframe.image.shape[1] / 36.0
            focal_lengths.append(focal_px)
        else:
            # Estimate from image size (typical smartphone ~70° FOV)
            focal_px = keyframe.image.shape[1] * DEFAULT_FOCAL_LENGTH_FACTOR
            focal_lengths.append(focal_px)

    # Reconstruct
    images = [kf.image for kf in keyframes]
    reconstruction = reconstructor.reconstruct(images, focal_lengths)

    # Generate point cloud from depth maps if reconstruction is sparse
    if len(reconstruction.get('points', [])) < 1000:
        logger.info("Reconstruction sparse, augmenting with depth-based point cloud")
        depth_result = generate_point_cloud_from_depth(keyframes, depth_data)
        reconstruction['depth_points'] = depth_result['points']
        reconstruction['per_frame_extents'] = depth_result['per_frame_extents']

    return reconstruction


def generate_point_cloud_from_depth(
    keyframes: List[KeyFrame],
    depth_data: List[Dict[str, Any]],
    sample_rate: int = 4
) -> Dict[str, Any]:
    """
    Generate point cloud from depth maps

    The depth maps are expected to be in metric scale (meters).
    Uses a pinhole camera model to backproject pixels to 3D.

    Args:
        keyframes: List of keyframes
        depth_data: Depth map data (with metric-scale depth values)
        sample_rate: Sample every Nth pixel

    Returns:
        Dict with:
            'points': Point cloud array (N, 3) in meters
            'per_frame_extents': List of per-frame P2/P98 extents for each axis
    """
    all_points = []
    per_frame_extents = []

    for keyframe, depth_info in zip(keyframes, depth_data):
        depth_map = depth_info['depth_map']
        image = keyframe.image

        h, w = depth_map.shape
        img_h, img_w = image.shape[:2]

        # Create pixel coordinates
        u = np.arange(0, w, sample_rate)
        v = np.arange(0, h, sample_rate)
        u_grid, v_grid = np.meshgrid(u, v)

        # Sample depth (already in meters from depth estimation)
        depth_sampled = depth_map[v_grid, u_grid]

        # Camera intrinsics estimation
        # Use keyframe focal length if available, otherwise estimate
        if keyframe.focal_length:
            # Convert mm focal length to pixels (assuming 36mm sensor width)
            fx = keyframe.focal_length * img_w / 36.0
            fy = fx
        else:
            # Estimate focal length from image size
            # Typical smartphone/webcam FOV is 60-80 degrees
            # FOV = 2 * atan(sensor_width / (2 * focal_length))
            # For 70 degree FOV: focal_length ≈ sensor_width / (2 * tan(35°)) ≈ 0.7 * width
            fx = fy = img_w * DEFAULT_FOCAL_LENGTH_FACTOR

        # Adjust focal length for depth map resolution if different from image
        scale_x = w / img_w
        scale_y = h / img_h
        fx_depth = fx * scale_x
        fy_depth = fy * scale_y

        # Principal point (assume centered)
        cx, cy = w / 2, h / 2

        # Backproject to 3D using pinhole camera model
        # X = (u - cx) * Z / fx
        # Y = (v - cy) * Z / fy
        # Z = depth
        z = depth_sampled
        x = (u_grid - cx) * z / fx_depth
        y = (v_grid - cy) * z / fy_depth

        # Stack to points
        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

        # Filter out invalid points (indoor depth range: 0.1m - 10m)
        valid_mask = (points[:, 2] > 0.1) & (points[:, 2] < 10.0)
        points = points[valid_mask]

        # Compute per-frame extents (P2/P98 for robustness)
        if len(points) > 10:
            p2 = np.percentile(points, 2, axis=0)
            p98 = np.percentile(points, 98, axis=0)

            # Depth-filtered height: restrict to P30-P70 depth band
            # where camera typically sees full floor-to-ceiling
            z_vals = points[:, 2]
            z_p30 = np.percentile(z_vals, 30)
            z_p70 = np.percentile(z_vals, 70)
            mid_depth_mask = (z_vals >= z_p30) & (z_vals <= z_p70)
            mid_depth_points = points[mid_depth_mask]

            if len(mid_depth_points) > 10:
                y_p5 = np.percentile(mid_depth_points[:, 1], 5)
                y_p95 = np.percentile(mid_depth_points[:, 1], 95)
                height_est = float(y_p95 - y_p5)
            else:
                height_est = float(p98[1] - p2[1])

            frame_extent = {
                'x_extent': float(p98[0] - p2[0]),
                'y_extent': float(p98[1] - p2[1]),
                'z_extent': float(p98[2] - p2[2]),
                'height_estimate': height_est,
            }
            per_frame_extents.append(frame_extent)

        all_points.append(points)

    if all_points:
        point_cloud = np.vstack(all_points)

        # Log point cloud statistics
        if len(point_cloud) > 0:
            bounds = point_cloud.max(axis=0) - point_cloud.min(axis=0)
            logger.info(f"Generated point cloud: {len(point_cloud)} points")
            logger.info(f"  Combined bounds: X={bounds[0]:.2f}m, Y={bounds[1]:.2f}m, Z={bounds[2]:.2f}m")

        if per_frame_extents:
            med_x = np.median([e['x_extent'] for e in per_frame_extents])
            med_y = np.median([e['y_extent'] for e in per_frame_extents])
            med_z = np.median([e['z_extent'] for e in per_frame_extents])
            logger.info(f"  Per-frame median extents: X={med_x:.2f}m, Y={med_y:.2f}m, Z={med_z:.2f}m")
            height_ests = [e['height_estimate'] for e in per_frame_extents if 'height_estimate' in e]
            if height_ests:
                logger.info(f"  Depth-filtered height median: {np.median(height_ests):.2f}m")

        return {'points': point_cloud, 'per_frame_extents': per_frame_extents}

    return {'points': np.zeros((0, 3)), 'per_frame_extents': []}
