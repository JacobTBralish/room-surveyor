"""Room layout extraction using plane fitting"""

from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import RANSACRegressor

from app.utils.logging import get_logger

logger = get_logger("processing.room_layout")


def extract_room_layout(
    point_cloud: np.ndarray,
    ransac_threshold: float = 0.05,
    min_points: int = 100,
    per_frame_extents: List[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Extract room layout (walls, floor, ceiling) from point cloud

    Args:
        point_cloud: Point cloud array (N, 3)
        ransac_threshold: RANSAC inlier threshold
        min_points: Minimum points for plane
        per_frame_extents: Per-frame P2/P98 extents from depth backprojection

    Returns:
        Room layout information
    """
    logger.info(f"Extracting room layout from {len(point_cloud)} points")

    if len(point_cloud) < min_points:
        logger.warning(f"Insufficient points for layout extraction: {len(point_cloud)}")
        return create_default_layout()

    # Extract floor plane (lowest horizontal plane)
    floor_plane, floor_points = extract_horizontal_plane(
        point_cloud,
        direction="bottom",
        threshold=ransac_threshold
    )

    # Extract ceiling plane (highest horizontal plane)
    ceiling_plane, ceiling_points = extract_horizontal_plane(
        point_cloud,
        direction="top",
        threshold=ransac_threshold
    )

    # Extract wall planes (vertical planes)
    walls = extract_vertical_planes(
        point_cloud,
        num_walls=4,
        threshold=ransac_threshold,
        min_points=min_points
    )

    # Estimate room dimensions
    dimensions = estimate_room_dimensions(
        point_cloud, floor_plane, ceiling_plane, walls,
        per_frame_extents=per_frame_extents
    )

    layout = {
        "floor_plane": floor_plane,
        "ceiling_plane": ceiling_plane,
        "walls": walls,
        "dimensions": dimensions
    }

    logger.info(f"Extracted layout: {len(walls)} walls, dimensions: {dimensions}")

    return layout


def extract_horizontal_plane(
    points: np.ndarray,
    direction: str = "bottom",
    threshold: float = 0.05
) -> Tuple[List[float], np.ndarray]:
    """
    Extract horizontal plane (floor or ceiling)

    Args:
        points: Point cloud
        direction: "bottom" for floor, "top" for ceiling
        threshold: RANSAC threshold

    Returns:
        Plane equation [a, b, c, d] and inlier points
    """
    if len(points) < 3:
        return [0, 0, 1, 0], np.zeros((0, 3))

    # Filter points by height
    z_values = points[:, 2]
    if direction == "bottom":
        # Take lower 30% of points
        z_threshold = np.percentile(z_values, 30)
        mask = z_values <= z_threshold
    else:
        # Take upper 30% of points
        z_threshold = np.percentile(z_values, 70)
        mask = z_values >= z_threshold

    candidate_points = points[mask]

    if len(candidate_points) < 3:
        return [0, 0, 1, 0], np.zeros((0, 3))

    # Fit plane using RANSAC
    try:
        X = candidate_points[:, :2]  # x, y
        y = candidate_points[:, 2]   # z

        ransac = RANSACRegressor(residual_threshold=threshold, random_state=42)
        ransac.fit(X, y)

        # Get plane equation: z = ax + by + c => ax + by - z + c = 0
        a, b = ransac.estimator_.coef_
        c = ransac.estimator_.intercept_

        plane = [float(a), float(b), -1.0, float(c)]

        # Get inliers
        inlier_mask = ransac.inlier_mask_
        inliers = candidate_points[inlier_mask]

        logger.info(f"Found {direction} plane with {len(inliers)} inliers")

        return plane, inliers

    except Exception as e:
        logger.error(f"Failed to fit {direction} plane: {str(e)}")
        return [0, 0, 1, 0], np.zeros((0, 3))


def extract_vertical_planes(
    points: np.ndarray,
    num_walls: int = 4,
    threshold: float = 0.05,
    min_points: int = 100
) -> List[Dict[str, Any]]:
    """
    Extract vertical wall planes

    Args:
        points: Point cloud
        num_walls: Number of walls to extract
        threshold: RANSAC threshold
        min_points: Minimum points per wall

    Returns:
        List of wall dictionaries
    """
    walls = []
    remaining_points = points.copy()

    for i in range(num_walls):
        if len(remaining_points) < min_points:
            break

        # Find best vertical plane
        wall_plane, wall_points, inlier_mask = find_vertical_plane(
            remaining_points,
            threshold=threshold
        )

        if len(wall_points) >= min_points:
            walls.append({
                "id": i,
                "plane": wall_plane,
                "num_points": len(wall_points),
                "bounds": get_plane_bounds(wall_points)
            })

            # Remove inliers for next iteration
            remaining_points = remaining_points[~inlier_mask]

            logger.info(f"Found wall {i} with {len(wall_points)} points")
        else:
            break

    return walls


def find_vertical_plane(
    points: np.ndarray,
    threshold: float = 0.05
) -> Tuple[List[float], np.ndarray, np.ndarray]:
    """
    Find a vertical plane in point cloud

    Args:
        points: Point cloud
        threshold: RANSAC threshold

    Returns:
        Plane equation, inlier points, inlier mask
    """
    if len(points) < 3:
        return [1, 0, 0, 0], np.zeros((0, 3)), np.zeros(len(points), dtype=bool)

    try:
        # For vertical planes, fit x or y as function of the other coordinate and z
        # Try both orientations and pick the best

        best_plane = None
        best_inliers = None
        best_mask = None
        max_inliers = 0

        # Try X = f(Y, Z) (YZ plane, perpendicular to X axis)
        try:
            X = points[:, [1, 2]]  # y, z
            y = points[:, 0]       # x

            ransac = RANSACRegressor(residual_threshold=threshold, random_state=42)
            ransac.fit(X, y)

            inlier_mask = ransac.inlier_mask_
            num_inliers = inlier_mask.sum()

            if num_inliers > max_inliers:
                b, c = ransac.estimator_.coef_
                d = ransac.estimator_.intercept_
                best_plane = [1.0, float(-b), float(-c), float(-d)]
                best_inliers = points[inlier_mask]
                best_mask = inlier_mask
                max_inliers = num_inliers
        except:
            pass

        # Try Y = f(X, Z) (XZ plane, perpendicular to Y axis)
        try:
            X = points[:, [0, 2]]  # x, z
            y = points[:, 1]       # y

            ransac = RANSACRegressor(residual_threshold=threshold, random_state=42)
            ransac.fit(X, y)

            inlier_mask = ransac.inlier_mask_
            num_inliers = inlier_mask.sum()

            if num_inliers > max_inliers:
                a, c = ransac.estimator_.coef_
                d = ransac.estimator_.intercept_
                best_plane = [float(-a), 1.0, float(-c), float(-d)]
                best_inliers = points[inlier_mask]
                best_mask = inlier_mask
                max_inliers = num_inliers
        except:
            pass

        if best_plane is not None:
            return best_plane, best_inliers, best_mask

    except Exception as e:
        logger.error(f"Failed to find vertical plane: {str(e)}")

    return [1, 0, 0, 0], np.zeros((0, 3)), np.zeros(len(points), dtype=bool)


def get_plane_bounds(points: np.ndarray) -> Dict[str, float]:
    """Get bounding box of plane points"""
    if len(points) == 0:
        return {"min_x": 0, "max_x": 0, "min_y": 0, "max_y": 0, "min_z": 0, "max_z": 0}

    return {
        "min_x": float(points[:, 0].min()),
        "max_x": float(points[:, 0].max()),
        "min_y": float(points[:, 1].min()),
        "max_y": float(points[:, 1].max()),
        "min_z": float(points[:, 2].min()),
        "max_z": float(points[:, 2].max())
    }


def estimate_room_dimensions(
    point_cloud: np.ndarray,
    floor_plane: List[float],
    ceiling_plane: List[float],
    walls: List[Dict[str, Any]],
    per_frame_extents: List[Dict[str, float]] = None
) -> Dict[str, float]:
    """
    Estimate room dimensions

    Args:
        point_cloud: Point cloud
        floor_plane: Floor plane equation
        ceiling_plane: Ceiling plane equation
        walls: List of wall planes
        per_frame_extents: Per-frame P2/P98 extents from depth backprojection

    Returns:
        Dimensions dictionary
    """
    if len(point_cloud) == 0:
        return {"length": 0.0, "width": 0.0, "height": 0.0}

    if per_frame_extents and len(per_frame_extents) >= 2:
        # Use per-frame extents to avoid inflation from combining multiple
        # frames without camera pose alignment.
        # Camera coordinates: X=horizontal, Y=vertical(height), Z=depth(forward)
        med_x = float(np.median([e['x_extent'] for e in per_frame_extents]))
        med_y = float(np.median([e['y_extent'] for e in per_frame_extents]))
        med_z = float(np.median([e['z_extent'] for e in per_frame_extents]))

        logger.info(f"Per-frame median extents: X={med_x:.2f}m, Y={med_y:.2f}m, Z={med_z:.2f}m")

        # Use depth-filtered height estimate if available (avoids frustum-inflated Y)
        height_estimates = [e['height_estimate'] for e in per_frame_extents
                           if 'height_estimate' in e]
        if height_estimates:
            height = float(np.median(height_estimates))
            logger.info(f"Using depth-filtered height: {height:.2f}m (raw Y: {med_y:.2f}m)")
        else:
            height = med_y

        # X and Z are horizontal → room width and length
        # Assign larger to length, smaller to width
        horiz = sorted([med_x, med_z])
        width = horiz[0]
        length = horiz[1]
    else:
        # Fallback: use combined point cloud bounds
        min_coords = np.percentile(point_cloud, 2, axis=0)
        max_coords = np.percentile(point_cloud, 98, axis=0)

        width = float(max_coords[0] - min_coords[0])
        length = float(max_coords[1] - min_coords[1])
        height = float(max_coords[2] - min_coords[2])

    return {
        "width": width,   # smaller horizontal dimension
        "length": length, # larger horizontal dimension
        "height": height  # vertical dimension
    }


def create_default_layout() -> Dict[str, Any]:
    """Create default layout when extraction fails"""
    return {
        "floor_plane": [0, 0, 1, 0],
        "ceiling_plane": [0, 0, 1, 3],
        "walls": [],
        "dimensions": {
            "width": 0.0,
            "length": 0.0,
            "height": 0.0
        }
    }
