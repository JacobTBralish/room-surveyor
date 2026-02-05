"""Transform internal data to output schema"""

from typing import Dict, Any, List
from uuid import uuid4
import numpy as np

from app.api.schemas import (
    RoomAnalysisResult,
    RoomGeometry,
    DetectedObject,
    Surface,
    WallInfo,
    SpatialRelationship,
    ProcessingMetadata,
    Measurement,
    BoundingBox3D,
    Point3D
)
from app.output.converters import get_alternate_units
from app.utils.logging import get_logger

logger = get_logger("output.schema_generator")


def generate_output_schema(
    job_id: str,
    mode: str,
    layout: Dict[str, Any],
    detections: List[Dict[str, Any]],
    spatial_analysis: Dict[str, Any],
    calibration: Dict[str, Any],
    processing_time: float,
    num_frames: int
) -> RoomAnalysisResult:
    """
    Generate output schema from processing results

    Args:
        job_id: Job ID
        mode: Processing mode
        layout: Room layout data
        detections: Object detections
        spatial_analysis: Spatial analysis results
        calibration: Scale calibration data
        processing_time: Total processing time
        num_frames: Number of frames processed

    Returns:
        RoomAnalysisResult
    """
    logger.info("Generating output schema")

    # Generate geometry
    geometry = generate_geometry(layout, calibration)

    # Generate objects
    objects = generate_objects(detections, spatial_analysis)

    # Generate surfaces
    surfaces = generate_surfaces(spatial_analysis)

    # Generate spatial relationships
    relationships = generate_relationships(spatial_analysis)

    # Generate metadata
    metadata = generate_metadata(
        mode=mode,
        calibration=calibration,
        processing_time=processing_time,
        num_frames=num_frames
    )

    result = RoomAnalysisResult(
        jobId=job_id,
        geometry=geometry,
        objects=objects,
        surfaces=surfaces,
        spatialRelationships=relationships,
        metadata=metadata
    )

    logger.info("Output schema generated successfully")

    return result


def generate_geometry(
    layout: Dict[str, Any],
    calibration: Dict[str, Any]
) -> RoomGeometry:
    """Generate room geometry"""
    dims = layout.get('dimensions', {})

    # Get dimensions with uncertainty based on calibration confidence
    calibration_confidence = calibration.get('confidence', 0.5)
    uncertainty_factor = 1.0 - calibration_confidence

    length = dims.get('length', 0.0)
    width = dims.get('width', 0.0)
    height = dims.get('height', 0.0)

    # Calculate uncertainties (as percentage of dimension)
    length_uncertainty = length * uncertainty_factor * 0.3
    width_uncertainty = width * uncertainty_factor * 0.3
    height_uncertainty = height * uncertainty_factor * 0.2

    # Create measurements
    length_meas = Measurement(
        value=length,
        uncertainty=length_uncertainty,
        confidence=calibration_confidence,
        alternateUnits=get_alternate_units(length, "length")
    )

    width_meas = Measurement(
        value=width,
        uncertainty=width_uncertainty,
        confidence=calibration_confidence,
        alternateUnits=get_alternate_units(width, "length")
    )

    height_meas = Measurement(
        value=height,
        uncertainty=height_uncertainty,
        confidence=calibration_confidence,
        alternateUnits=get_alternate_units(height, "length")
    )

    # Calculate floor area and volume
    floor_area = length * width
    volume = length * width * height

    floor_area_meas = Measurement(
        value=floor_area,
        uncertainty=floor_area * uncertainty_factor * 0.3,
        confidence=calibration_confidence,
        alternateUnits=get_alternate_units(floor_area, "area")
    )

    volume_meas = Measurement(
        value=volume,
        uncertainty=volume * uncertainty_factor * 0.3,
        confidence=calibration_confidence,
        alternateUnits=get_alternate_units(volume, "volume")
    )

    # Generate walls
    walls = generate_walls(layout)

    return RoomGeometry(
        length=length_meas,
        width=width_meas,
        height=height_meas,
        floorArea=floor_area_meas,
        volume=volume_meas,
        walls=walls
    )


def generate_walls(layout: Dict[str, Any]) -> List[WallInfo]:
    """Generate wall information"""
    walls = []
    wall_data = layout.get('walls', [])

    wall_types = ['back', 'front', 'left', 'right']

    for i, wall in enumerate(wall_data[:4]):  # Max 4 walls
        wall_type = wall_types[i] if i < len(wall_types) else 'unknown'

        plane = wall.get('plane', [0, 0, 0, 0])
        bounds = wall.get('bounds', {})

        # Create corners from bounds
        corners = [
            Point3D(
                x=bounds.get('min_x', 0),
                y=bounds.get('min_y', 0),
                z=bounds.get('min_z', 0)
            ),
            Point3D(
                x=bounds.get('max_x', 0),
                y=bounds.get('min_y', 0),
                z=bounds.get('min_z', 0)
            ),
            Point3D(
                x=bounds.get('max_x', 0),
                y=bounds.get('max_y', 0),
                z=bounds.get('max_z', 0)
            ),
            Point3D(
                x=bounds.get('min_x', 0),
                y=bounds.get('max_y', 0),
                z=bounds.get('max_z', 0)
            )
        ]

        wall_info = WallInfo(
            type=wall_type,
            planeEquation=plane,
            corners=corners,
            features=[],
            confidence=0.7
        )

        walls.append(wall_info)

    # Ensure we have at least 4 walls
    while len(walls) < 4:
        walls.append(WallInfo(
            type=wall_types[len(walls)],
            planeEquation=[0, 0, 0, 0],
            corners=[Point3D(x=0, y=0, z=0)] * 4,
            features=[],
            confidence=0.3
        ))

    return walls


def generate_objects(
    detections: List[Dict[str, Any]],
    spatial_analysis: Dict[str, Any]
) -> List[DetectedObject]:
    """Generate detected objects"""
    objects = []
    positions = spatial_analysis.get('object_positions', [])

    for det in detections:
        # Find corresponding position
        pos_data = next(
            (p for p in positions if p['class'] == det['class']),
            None
        )

        if pos_data:
            position = pos_data['position']
        else:
            # Default position
            position = {'x': 0.0, 'y': 0.0, 'z': 0.0}

        # Create bounding box
        bbox_size = det.get('bbox_size', [1.0, 1.0])

        bbox = BoundingBox3D(
            center=Point3D(x=position['x'], y=position['y'], z=position['z']),
            dimensions=Point3D(
                x=bbox_size[0],
                y=bbox_size[1],
                z=0.5  # Estimate height
            ),
            rotation=0.0
        )

        obj = DetectedObject(
            type=det['class'],
            boundingBox=bbox,
            confidence=det['confidence'],
            attributes={}
        )

        objects.append(obj)

    return objects


def generate_surfaces(spatial_analysis: Dict[str, Any]) -> List[Surface]:
    """Generate placeable surfaces"""
    surfaces_data = spatial_analysis.get('surfaces', [])
    surfaces = []

    for surf_data in surfaces_data:
        pos = surf_data['position']
        dims = surf_data['dimensions']
        normal = surf_data['normal']

        surface = Surface(
            type=surf_data['type'],
            objectId=surf_data.get('object_id'),
            position=Point3D(x=pos['x'], y=pos['y'], z=pos['z']),
            dimensions=Point3D(x=dims['x'], y=dims['y'], z=dims['z']),
            normal=Point3D(x=normal['x'], y=normal['y'], z=normal['z']),
            isHorizontal=surf_data['is_horizontal'],
            confidence=surf_data['confidence']
        )

        surfaces.append(surface)

    return surfaces


def generate_relationships(
    spatial_analysis: Dict[str, Any]
) -> List[SpatialRelationship]:
    """Generate spatial relationships"""
    relationships_data = spatial_analysis.get('relationships', [])
    relationships = []

    for rel_data in relationships_data:
        rel = SpatialRelationship(
            objectId=rel_data['object_id'],
            relatedObjectId=rel_data['related_object_id'],
            relationship=rel_data['relationship'],
            distance=rel_data.get('distance')
        )

        relationships.append(rel)

    return relationships


def generate_metadata(
    mode: str,
    calibration: Dict[str, Any],
    processing_time: float,
    num_frames: int
) -> ProcessingMetadata:
    """Generate processing metadata"""
    models_used = [
        "Depth Anything V2",
        "YOLO-World",
        "SAM 2"
    ]

    # Add COLMAP if reconstruction was used
    calib_method = calibration.get('method', 'none')
    if 'object_priors' not in calib_method and calib_method not in ['none', 'fallback', 'default']:
        models_used.append("COLMAP")

    warnings = []
    confidence = calibration.get('confidence', 0)

    # Add context about calibration method
    if 'object_priors' in calib_method:
        depth_details = calibration.get('depth_scale_details', {})
        num_objects = depth_details.get('num_objects', 0)
        if num_objects > 0:
            logger.info(f"Calibration used {num_objects} detected objects for scale estimation")

    # Add warnings based on calibration confidence
    if confidence < 0.5:
        warnings.append(
            f"Low scale calibration confidence ({confidence:.2f}). "
            "Dimensions may be significantly less accurate. "
            "Try including doors, tables, or chairs in the images for better calibration."
        )
    elif confidence < 0.7:
        warnings.append(
            f"Moderate scale calibration confidence ({confidence:.2f}). "
            "Dimensions are approximate."
        )

    if num_frames < 4:
        warnings.append(
            f"Only {num_frames} frames processed. More images recommended for better accuracy."
        )

    metadata = ProcessingMetadata(
        mode=mode,
        processingTimeSeconds=processing_time,
        inputFramesUsed=num_frames,
        modelsUsed=models_used,
        calibrationMethod=calib_method,
        warnings=warnings
    )

    return metadata
