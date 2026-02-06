"""Configuration management using pydantic-settings"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
import yaml
from pathlib import Path


def _config_dir() -> Path:
    """Project root config directory (app/config/settings.py -> project_root/config)."""
    return Path(__file__).parent.parent.parent / "config"


class APIConfig(BaseModel):
    """API configuration"""
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = ["http://localhost:3000"]


class ModelConfig(BaseModel):
    """Individual model configuration"""
    name: str
    precision: str = "fp16"
    device: str = "cuda"
    batch_size: Optional[int] = 1
    max_resolution: Optional[int] = None
    confidence_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None
    classes: Optional[List[str]] = None
    min_num_matches: Optional[int] = None
    max_reproj_error: Optional[float] = None
    method: Optional[str] = None


class ModelsConfig(BaseModel):
    """All models configuration"""
    depth: ModelConfig
    detector: ModelConfig
    segmentation: ModelConfig
    reconstruction: ModelConfig


class VideoProcessingConfig(BaseModel):
    """Video processing configuration"""
    frame_interval: float = 0.5
    max_frames: int = 30
    keyframe_count: int = 12


class ImagesProcessingConfig(BaseModel):
    """Image processing configuration"""
    min_count: int = 4
    max_count: int = 20
    quality_threshold: int = 50


class ProcessingModeConfig(BaseModel):
    """Processing mode configuration"""
    keyframe_count: int
    skip_reconstruction: bool = False
    enable_reconstruction: bool = True
    enable_dense_mvs: bool = False
    max_time_seconds: int


class ProcessingConfig(BaseModel):
    """Processing configuration"""
    max_vram_gb: float = 6.0
    max_image_size: int = 1920
    video: VideoProcessingConfig
    images: ImagesProcessingConfig
    modes: Dict[str, ProcessingModeConfig]


class ReferenceObjectConfig(BaseModel):
    """Reference object for scale calibration"""
    height: Optional[float] = None
    width: Optional[float] = None
    size: Optional[float] = None


class CalibrationConfig(BaseModel):
    """Scale calibration configuration"""
    reference_objects: Dict[str, ReferenceObjectConfig]
    confidence_thresholds: Dict[str, float]


class CoordinateSystemConfig(BaseModel):
    """Coordinate system configuration"""
    origin: str = "back_left_floor"
    x_axis: str = "left_to_right"
    y_axis: str = "back_to_front"
    z_axis: str = "floor_to_ceiling"


class OutputConfig(BaseModel):
    """Output configuration"""
    coordinate_system: CoordinateSystemConfig
    units: str = "meters"
    precision: int = 3


class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/room_surveyor.log"


class Settings(BaseSettings):
    """Application settings"""
    environment: str = "local"
    api: APIConfig = Field(default_factory=APIConfig)
    models: ModelsConfig
    processing: ProcessingConfig
    calibration: CalibrationConfig
    output: OutputConfig
    logging: LoggingConfig

    @classmethod
    def from_yaml(cls, config_path: str) -> "Settings":
        """Load settings from YAML file"""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)

        return cls(**config_dict)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get application settings singleton"""
    global _settings
    if _settings is None:
        config_path = _config_dir() / "local.yaml"
        if config_path.exists():
            _settings = Settings.from_yaml(str(config_path))
        else:
            raise RuntimeError("Configuration file not found. Please create config/local.yaml")
    return _settings


def reload_settings(config_path: Optional[str] = None):
    """Reload settings from configuration file"""
    global _settings
    if config_path is None:
        config_path = str(_config_dir() / "local.yaml")
    _settings = Settings.from_yaml(config_path)
