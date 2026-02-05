"""Spatial analysis and relationships"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from app.utils.logging import get_logger

logger = get_logger("processing.spatial_analysis")


def analyze_spatial_relationships(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Analyze spatial relationships between objects

    Args:
        detections: Detected objects
        layout: Room layout

    Returns:
        Spatial analysis results
    """
    logger.info("Analyzing spatial relationships")

    # Determine room orientation (front/back walls)
    orientation = determine_room_orientation(detections, layout)

    # Calculate object positions relative to walls
    object_positions = calculate_object_positions(detections, layout, orientation)

    # Identify object relationships (adjacent, on, near, etc.)
    relationships = identify_relationships(detections, object_positions)

    # Identify placeable surfaces
    surfaces = identify_placeable_surfaces(detections, layout)

    return {
        "orientation": orientation,
        "object_positions": object_positions,
        "relationships": relationships,
        "surfaces": surfaces
    }


def determine_room_orientation(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Determine room orientation (front/back walls)

    Rules:
    - Door wall is typically the back wall
    - TV/display wall is typically the front wall

    Args:
        detections: Detected objects
        layout: Room layout

    Returns:
        Orientation information
    """
    orientation = {
        "front_wall": None,
        "back_wall": None,
        "confidence": 0.5
    }

    # Check for door
    door_detections = [d for d in detections if d['class'] == 'door']
    if door_detections:
        # Door is typically on back wall
        # Assume door is in the image with smallest Y coordinate (back of room)
        door = min(door_detections, key=lambda d: d['bbox_center'][1])
        orientation["back_wall"] = "bottom"  # In image space
        orientation["confidence"] = 0.8

    # Check for TV/display
    display_detections = [
        d for d in detections
        if d['class'] in ['tv', 'monitor', 'display', 'projector screen']
    ]
    if display_detections:
        # TV is typically on front wall
        display = max(display_detections, key=lambda d: d['confidence'])
        orientation["front_wall"] = "top"  # In image space
        orientation["confidence"] = 0.8

    logger.info(f"Room orientation: {orientation}")

    return orientation


def calculate_object_positions(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any],
    orientation: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Calculate object positions relative to room

    Args:
        detections: Detected objects
        layout: Room layout
        orientation: Room orientation

    Returns:
        List of object positions
    """
    positions = []

    dimensions = layout.get('dimensions', {})
    room_width = dimensions.get('width', 1.0)
    room_length = dimensions.get('length', 1.0)

    for det in detections:
        # Estimate 3D position (simplified, assuming objects are on floor)
        bbox_center = det['bbox_center']

        # Normalize to room coordinates (0-1)
        # This is a simplified mapping, would be more accurate with full 3D reconstruction
        x_norm = bbox_center[0] / 1920  # Assuming 1920px width
        y_norm = bbox_center[1] / 1080  # Assuming 1080px height

        # Convert to meters
        x_pos = x_norm * room_width
        y_pos = y_norm * room_length
        z_pos = 0.0  # Assume on floor for now

        position = {
            "object_id": det.get('id', f"obj_{len(positions)}"),
            "class": det['class'],
            "position": {
                "x": float(x_pos),
                "y": float(y_pos),
                "z": float(z_pos)
            },
            "bbox": det['bbox'],
            "confidence": det['confidence']
        }

        positions.append(position)

    return positions


def identify_relationships(
    detections: List[Dict[str, Any]],
    positions: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Identify spatial relationships between objects

    Args:
        detections: Detected objects
        positions: Object positions

    Returns:
        List of relationships
    """
    relationships = []

    # Find chairs near tables
    tables = [p for p in positions if 'table' in p['class'].lower()]
    chairs = [p for p in positions if 'chair' in p['class'].lower()]

    for table in tables:
        table_pos = np.array([
            table['position']['x'],
            table['position']['y'],
            table['position']['z']
        ])

        for chair in chairs:
            chair_pos = np.array([
                chair['position']['x'],
                chair['position']['y'],
                chair['position']['z']
            ])

            distance = np.linalg.norm(table_pos - chair_pos)

            # If chair is within 2 meters of table, they're related
            if distance < 2.0:
                relationships.append({
                    "object_id": chair['object_id'],
                    "related_object_id": table['object_id'],
                    "relationship": "adjacent_to",
                    "distance": float(distance)
                })

    logger.info(f"Identified {len(relationships)} spatial relationships")

    return relationships


def identify_placeable_surfaces(
    detections: List[Dict[str, Any]],
    layout: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Identify placeable surfaces for devices

    Args:
        detections: Detected objects
        layout: Room layout

    Returns:
        List of surface definitions
    """
    surfaces = []

    # Tables are placeable surfaces
    for det in detections:
        if 'table' in det['class'].lower() or 'desk' in det['class'].lower():
            # Estimate surface dimensions
            bbox_size = det['bbox_size']

            surface = {
                "id": f"surface_{len(surfaces)}",
                "type": "table",
                "object_id": det.get('id'),
                "position": {
                    "x": det['bbox_center'][0],
                    "y": det['bbox_center'][1],
                    "z": 0.75  # Typical table height
                },
                "dimensions": {
                    "x": bbox_size[0],
                    "y": bbox_size[1],
                    "z": 0.05  # Surface thickness
                },
                "normal": {"x": 0.0, "y": 0.0, "z": 1.0},
                "is_horizontal": True,
                "confidence": det['confidence']
            }

            surfaces.append(surface)

    # Credenzas are also placeable
    for det in detections:
        if 'credenza' in det['class'].lower() or 'cabinet' in det['class'].lower():
            bbox_size = det['bbox_size']

            surface = {
                "id": f"surface_{len(surfaces)}",
                "type": "credenza",
                "object_id": det.get('id'),
                "position": {
                    "x": det['bbox_center'][0],
                    "y": det['bbox_center'][1],
                    "z": 0.85  # Typical credenza height
                },
                "dimensions": {
                    "x": bbox_size[0],
                    "y": bbox_size[1],
                    "z": 0.05
                },
                "normal": {"x": 0.0, "y": 0.0, "z": 1.0},
                "is_horizontal": True,
                "confidence": det['confidence']
            }

            surfaces.append(surface)

    logger.info(f"Identified {len(surfaces)} placeable surfaces")

    return surfaces
