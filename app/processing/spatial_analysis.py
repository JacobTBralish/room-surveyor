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

    # Deduplicate same-class objects with similar 3D positions
    object_positions, detections = deduplicate_by_position(
        object_positions, detections, distance_threshold=1.0
    )

    # Identify object relationships (adjacent, on, near, etc.)
    relationships = identify_relationships(detections, object_positions)

    # Identify placeable surfaces
    surfaces = identify_placeable_surfaces(detections, layout)

    return {
        "orientation": orientation,
        "object_positions": object_positions,
        "detections": detections,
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
        detections: Detected objects (with 'image_size' and 'id' fields)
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
        # Prefer 3D position from depth backprojection
        pos_3d = det.get('position_3d')
        if pos_3d:
            x_pos = pos_3d['x']
            y_pos = pos_3d['y']
            z_pos = pos_3d['z']
        else:
            # Fallback: pixel-to-room normalization
            bbox_center = det['bbox_center']
            img_w, img_h = det.get('image_size', (1920, 1080))

            x_norm = bbox_center[0] / img_w
            y_norm = bbox_center[1] / img_h

            x_pos = x_norm * room_width
            y_pos = y_norm * room_length
            z_pos = 0.0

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


def deduplicate_by_position(
    positions: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    distance_threshold: float = 0.5
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Deduplicate same-class objects whose 3D positions are within threshold.

    When multiple detections of the same class are within distance_threshold
    meters of each other, keep only the highest-confidence one.

    Args:
        positions: Object positions from calculate_object_positions
        detections: Original detections list (parallel to positions)
        distance_threshold: Minimum distance in meters between same-class objects

    Returns:
        Filtered (positions, detections) tuple
    """
    if len(positions) <= 1:
        return positions, detections

    # Build a map from object_id to (position, detection, index)
    pos_by_id = {p['object_id']: p for p in positions}
    det_by_id = {d.get('id', f"obj_{i}"): d for i, d in enumerate(detections)}

    # Group positions by class
    class_groups: Dict[str, List[Dict[str, Any]]] = {}
    for pos in positions:
        cls = pos['class']
        if cls not in class_groups:
            class_groups[cls] = []
        class_groups[cls].append(pos)

    keep_ids = set()

    for cls, group in class_groups.items():
        if len(group) <= 1:
            keep_ids.add(group[0]['object_id'])
            continue

        # Sort by confidence (highest first)
        group = sorted(group, key=lambda p: p['confidence'], reverse=True)

        # Greedy dedup: keep highest confidence, remove nearby duplicates
        kept = []
        for pos in group:
            p = np.array([pos['position']['x'], pos['position']['y'], pos['position']['z']])
            is_dup = False
            for kept_pos in kept:
                kp = np.array([kept_pos['position']['x'], kept_pos['position']['y'], kept_pos['position']['z']])
                if np.linalg.norm(p - kp) < distance_threshold:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(pos)
                keep_ids.add(pos['object_id'])

        removed = len(group) - len(kept)
        if removed > 0:
            logger.info(f"Deduplicated {removed} duplicate '{cls}' detections (kept {len(kept)})")

    # Filter both lists
    filtered_positions = [p for p in positions if p['object_id'] in keep_ids]
    filtered_detections = [d for d in detections if d.get('id') in keep_ids]

    logger.info(f"Deduplication: {len(positions)} -> {len(filtered_positions)} objects")

    return filtered_positions, filtered_detections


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


def _bbox_to_meters(
    bbox_size: List[float],
    image_size: Tuple[int, int],
    room_width: float,
    room_length: float
) -> Tuple[float, float]:
    """Convert pixel bbox dimensions to meters using room-relative scaling."""
    img_w, img_h = image_size
    width_m = (bbox_size[0] / img_w) * room_width
    depth_m = (bbox_size[1] / img_h) * room_length
    return width_m, depth_m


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

    dimensions = layout.get('dimensions', {})
    room_width = dimensions.get('width', 1.0)
    room_length = dimensions.get('length', 1.0)

    # Tables are placeable surfaces
    for det in detections:
        if 'table' in det['class'].lower() or 'desk' in det['class'].lower():
            bbox_size = det['bbox_size']
            img_size = det.get('image_size', (1920, 1080))
            img_w, img_h = img_size

            # Convert pixel dimensions to meters
            width_m, depth_m = _bbox_to_meters(bbox_size, img_size, room_width, room_length)

            # Convert position to meters
            x_m = (det['bbox_center'][0] / img_w) * room_width
            y_m = (det['bbox_center'][1] / img_h) * room_length

            surface = {
                "id": f"surface_{len(surfaces)}",
                "type": "table",
                "object_id": det.get('id'),
                "position": {
                    "x": float(x_m),
                    "y": float(y_m),
                    "z": 0.75  # Typical table height
                },
                "dimensions": {
                    "x": float(width_m),
                    "y": float(depth_m),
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
            img_size = det.get('image_size', (1920, 1080))
            img_w, img_h = img_size

            width_m, depth_m = _bbox_to_meters(bbox_size, img_size, room_width, room_length)

            x_m = (det['bbox_center'][0] / img_w) * room_width
            y_m = (det['bbox_center'][1] / img_h) * room_length

            surface = {
                "id": f"surface_{len(surfaces)}",
                "type": "credenza",
                "object_id": det.get('id'),
                "position": {
                    "x": float(x_m),
                    "y": float(y_m),
                    "z": 0.85  # Typical credenza height
                },
                "dimensions": {
                    "x": float(width_m),
                    "y": float(depth_m),
                    "z": 0.05
                },
                "normal": {"x": 0.0, "y": 0.0, "z": 1.0},
                "is_horizontal": True,
                "confidence": det['confidence']
            }

            surfaces.append(surface)

    logger.info(f"Identified {len(surfaces)} placeable surfaces")

    return surfaces
