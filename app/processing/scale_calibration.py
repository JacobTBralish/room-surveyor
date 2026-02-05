"""Scale calibration using reference objects"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger("processing.scale_calibration")


def calibrate_scale(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Calibrate scale using tiered approach

    Args:
        detections: Detected objects
        layout: Room layout

    Returns:
        Calibration result with scale factor and method
    """
    settings = get_settings()
    logger.info("Starting scale calibration")

    # Tier 1: QR code (not implemented yet)
    # qr_calibration = calibrate_from_qr(detections)
    # if qr_calibration:
    #     return qr_calibration

    # Tier 2: Standard objects (door, ceiling tiles)
    standard_calibration = calibrate_from_standard_objects(detections, layout)
    if standard_calibration:
        return standard_calibration

    # Tier 3: Proportional estimation from furniture
    proportional_calibration = calibrate_from_proportions(detections, layout)
    if proportional_calibration:
        return proportional_calibration

    # Default: no calibration (scale = 1.0, low confidence)
    logger.warning("No calibration method successful, using default scale")
    return {
        "scale_factor": 1.0,
        "method": "none",
        "confidence": 0.3,
        "reference_object": None
    }


def calibrate_from_standard_objects(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """
    Calibrate from standard objects (doors)

    Note: This requires 3D object localization which is not yet implemented.
    For now, we use the room proportions method as fallback.

    Args:
        detections: Detected objects (2D detections in pixel space)
        layout: Room layout (3D dimensions in reconstruction units)

    Returns:
        Calibration result or None
    """
    settings = get_settings()
    ref_objects = settings.calibration.reference_objects

    # Check for standard door
    for det in detections:
        if det['class'] == 'door':
            # Standard door: typically 2.0m high x 0.9m wide
            door_height_real = ref_objects['standard_door'].height  # meters (typically 2.0)

            # Use room height and estimate door occupies ~80% of it
            scene_height = layout['dimensions']['height']
            if scene_height > 0:
                door_height_ratio = 0.85  # Door is typically 85% of room height

                # Calculate scale factor
                # door_real = scene_height * scale * door_ratio
                # scale = door_real / (scene_height * door_ratio)
                scale_factor = door_height_real / (scene_height * door_height_ratio)

                logger.info(f"Calibrated from door: scale={scale_factor:.3f}")
                logger.info(f"  Scene height: {scene_height:.3f} units, Door ratio: {door_height_ratio:.2f}")

                return {
                    "scale_factor": float(scale_factor),
                    "method": "standard_door",
                    "confidence": 0.75,
                    "reference_object": "door"
                }

    return None


def calibrate_from_proportions(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """
    Calibrate from room proportions and typical dimensions

    Args:
        detections: Detected objects
        layout: Room layout (dimensions in reconstruction units)

    Returns:
        Calibration result or None
    """
    dimensions = layout.get('dimensions', {})
    height = dimensions.get('height', 0)
    width = dimensions.get('width', 0)
    length = dimensions.get('length', 0)

    # Skip if dimensions are invalid
    if height <= 0 or width <= 0 or length <= 0:
        logger.warning("Invalid layout dimensions for calibration")
        return None

    logger.info(f"Layout dimensions (reconstruction units): {width:.3f} x {length:.3f} x {height:.3f}")

    # Use ceiling height as primary calibration reference
    # Typical room ceiling heights: 2.4m (8ft) to 3.0m (10ft)
    # Average: 2.7m (9ft)

    # Calculate aspect ratio to estimate if this is a tall ceiling room
    floor_area_units = width * length
    volume_units = floor_area_units * height

    # If height is proportionally large compared to floor area, might be tall ceiling
    height_ratio = height / np.sqrt(floor_area_units) if floor_area_units > 0 else 1.0

    # Typical height ratio for standard rooms: 0.4-0.6
    # High ceiling rooms: 0.7-1.2
    if height_ratio > 0.7:
        typical_height_m = 3.5  # High ceiling (11-12 ft)
        confidence = 0.50
    elif height_ratio > 0.5:
        typical_height_m = 2.7  # Standard ceiling (9 ft)
        confidence = 0.60
    else:
        typical_height_m = 2.4  # Low ceiling (8 ft)
        confidence = 0.55

    # Calculate scale factor from height
    scale_factor = typical_height_m / height

    logger.info(f"Height ratio: {height_ratio:.3f}, estimated typical height: {typical_height_m:.2f}m")
    logger.info(f"Calculated scale factor: {scale_factor:.3f}")

    # Verify reasonableness by checking final dimensions
    final_width_m = width * scale_factor
    final_length_m = length * scale_factor
    final_height_m = height * scale_factor

    logger.info(f"Final dimensions: {final_width_m:.2f}m x {final_length_m:.2f}m x {final_height_m:.2f}m")
    logger.info(f"Final dimensions: {final_width_m*3.281:.1f}ft x {final_length_m*3.281:.1f}ft x {final_height_m*3.281:.1f}ft")

    # Sanity check: room should be 2-20m in each dimension
    if not (2 < final_width_m < 20 and 2 < final_length_m < 20 and 2 < final_height_m < 5):
        logger.warning(f"Final dimensions out of reasonable range, reducing confidence")
        confidence *= 0.7

    return {
        "scale_factor": float(scale_factor),
        "method": "room_proportions",
        "confidence": confidence,
        "reference_object": "room_height"
    }


def apply_scale_calibration(
    layout: Dict[str, Any],
    detections: List[Dict[str, Any]],
    calibration: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Apply scale calibration to layout and detections

    Args:
        layout: Room layout
        detections: Detected objects
        calibration: Calibration result

    Returns:
        Scaled layout and detections
    """
    scale = calibration['scale_factor']

    logger.info(f"Applying scale factor: {scale:.3f}")

    # Scale layout dimensions
    if 'dimensions' in layout:
        for key in ['width', 'length', 'height']:
            if key in layout['dimensions']:
                layout['dimensions'][key] *= scale

    # Scale wall bounds
    if 'walls' in layout:
        for wall in layout['walls']:
            if 'bounds' in wall:
                for key in wall['bounds']:
                    wall['bounds'][key] *= scale

    # Scale detections (if they have 3D information)
    # For now, detections are in 2D image space, will be converted to 3D later

    return layout, detections
