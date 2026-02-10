"""Pydantic schemas matching TypeScript types"""

from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field
from datetime import datetime
from uuid import UUID, uuid4


# Input Schemas

class ImageInput(BaseModel):
    """Input image data"""
    data: str = Field(..., description="Base64 encoded image data")
    format: str = Field(..., description="Image format (jpeg, png, etc.)")


class VideoInput(BaseModel):
    """Input video data"""
    data: str = Field(..., description="Base64 encoded video data")
    format: str = Field(..., description="Video format (mp4, avi, etc.)")
    pass_id: Optional[int] = Field(None, description="Pass identifier (0=level, 1=tilted down)")


class ReferenceMeasurement(BaseModel):
    """A known real-world measurement for scale calibration"""
    dimension: Literal["length", "width", "height"] = Field(..., description="Which room dimension")
    value_meters: float = Field(..., gt=0, description="Known measurement in meters")


class AnalysisRequest(BaseModel):
    """Room analysis request"""
    mode: Literal["fast", "standard", "high_accuracy"] = Field(
        default="standard",
        description="Processing mode"
    )
    inputType: Literal["images", "video"] = Field(..., description="Input type")
    images: Optional[List[ImageInput]] = Field(None, description="Input images (4-20)")
    video: Optional[VideoInput] = Field(None, description="Input video (15-30 seconds)")
    videos: Optional[List[VideoInput]] = Field(
        None, description="Multi-pass videos (e.g. level + tilted for full coverage)"
    )
    references: Optional[List[ReferenceMeasurement]] = Field(
        None, description="Known room measurements for scale calibration (1-3)"
    )


# Output Schemas

class Point3D(BaseModel):
    """3D point coordinates"""
    x: float = Field(..., description="X coordinate in meters")
    y: float = Field(..., description="Y coordinate in meters")
    z: float = Field(..., description="Z coordinate in meters")


class BoundingBox3D(BaseModel):
    """3D bounding box"""
    center: Point3D = Field(..., description="Center point")
    dimensions: Point3D = Field(..., description="Width (x), depth (y), height (z)")
    rotation: float = Field(0.0, description="Rotation around Z-axis in radians")


class Measurement(BaseModel):
    """Measurement with uncertainty"""
    value: float = Field(..., description="Measured value in meters")
    uncertainty: float = Field(..., description="Uncertainty range in meters")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score 0-1")
    alternateUnits: Optional[Dict[str, float]] = Field(
        None,
        description="Alternate units (feet, inches, etc.)"
    )


class DetectedObject(BaseModel):
    """Detected object in the room"""
    id: str = Field(default_factory=lambda: str(uuid4()), description="Unique ID")
    type: str = Field(..., description="Object type (table, chair, etc.)")
    subtype: Optional[str] = Field(None, description="Object subtype")
    boundingBox: BoundingBox3D = Field(..., description="3D bounding box")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    attributes: Dict[str, Any] = Field(default_factory=dict, description="Additional attributes")


class Surface(BaseModel):
    """Placeable surface"""
    id: str = Field(default_factory=lambda: str(uuid4()), description="Unique ID")
    type: Literal["table", "credenza", "shelf", "floor", "wall"] = Field(
        ...,
        description="Surface type"
    )
    objectId: Optional[str] = Field(None, description="Parent object ID")
    position: Point3D = Field(..., description="Surface center position")
    dimensions: Point3D = Field(..., description="Surface dimensions")
    normal: Point3D = Field(..., description="Surface normal vector")
    isHorizontal: bool = Field(..., description="Whether surface is horizontal")
    loadCapacity: Optional[str] = Field(None, description="Estimated load capacity")
    confidence: float = Field(..., ge=0, le=1, description="Confidence score")


class WallInfo(BaseModel):
    """Wall information"""
    id: str = Field(default_factory=lambda: str(uuid4()), description="Unique ID")
    type: Literal["front", "back", "left", "right"] = Field(..., description="Wall position")
    planeEquation: List[float] = Field(..., description="Plane equation [a, b, c, d]")
    corners: List[Point3D] = Field(..., description="Wall corners")
    features: List[str] = Field(default_factory=list, description="Features (door, window, etc.)")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")


class RoomGeometry(BaseModel):
    """Room geometry information"""
    length: Measurement = Field(..., description="Room length (Y-axis)")
    width: Measurement = Field(..., description="Room width (X-axis)")
    height: Measurement = Field(..., description="Room height (Z-axis)")
    floorArea: Measurement = Field(..., description="Floor area")
    volume: Measurement = Field(..., description="Room volume")
    walls: List[WallInfo] = Field(..., description="Wall information")


class SpatialRelationship(BaseModel):
    """Spatial relationship between objects"""
    objectId: str = Field(..., description="Object ID")
    relatedObjectId: str = Field(..., description="Related object ID")
    relationship: str = Field(..., description="Relationship type (adjacent, on, near, etc.)")
    distance: Optional[float] = Field(None, description="Distance in meters")


class ProcessingMetadata(BaseModel):
    """Processing metadata"""
    mode: str = Field(..., description="Processing mode used")
    processingTimeSeconds: float = Field(..., description="Total processing time")
    inputFramesUsed: int = Field(..., description="Number of frames used")
    inputPasses: int = Field(1, description="Number of video passes used (1=single, 2=two-pass)")
    modelsUsed: List[str] = Field(..., description="Models used")
    calibrationMethod: Optional[str] = Field(None, description="Scale calibration method")
    warnings: List[str] = Field(default_factory=list, description="Processing warnings")


class RoomAnalysisResult(BaseModel):
    """Complete room analysis result"""
    jobId: str = Field(default_factory=lambda: str(uuid4()), description="Job ID")
    geometry: RoomGeometry = Field(..., description="Room geometry")
    objects: List[DetectedObject] = Field(..., description="Detected objects")
    surfaces: List[Surface] = Field(..., description="Placeable surfaces")
    spatialRelationships: List[SpatialRelationship] = Field(
        default_factory=list,
        description="Spatial relationships"
    )
    metadata: ProcessingMetadata = Field(..., description="Processing metadata")


# Job Status Schemas

class JobStatus(BaseModel):
    """Job status response"""
    jobId: str = Field(..., description="Job ID")
    status: Literal["queued", "processing", "completed", "failed"] = Field(
        ...,
        description="Job status"
    )
    progress: Optional[float] = Field(None, ge=0, le=100, description="Progress percentage")
    currentStage: Optional[str] = Field(None, description="Current processing stage")
    estimatedCompletionSeconds: Optional[int] = Field(
        None,
        description="Estimated time to completion"
    )
    progressUrl: str = Field(..., description="URL to check progress")
    createdAt: datetime = Field(default_factory=datetime.utcnow, description="Creation time")
    updatedAt: datetime = Field(default_factory=datetime.utcnow, description="Last update time")


class JobResponse(JobStatus):
    """Job creation response"""
    pass


class JobResult(JobStatus):
    """Job result with analysis data"""
    result: Optional[RoomAnalysisResult] = Field(None, description="Analysis result if completed")
    error: Optional[str] = Field(None, description="Error message if failed")


# Health Check

class HealthCheck(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Service version")
    models_loaded: bool = Field(..., description="Whether models are loaded")
    gpu_available: bool = Field(..., description="Whether GPU is available")
