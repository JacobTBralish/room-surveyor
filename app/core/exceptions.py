"""Custom exceptions"""


class RoomSurveyorException(Exception):
    """Base exception for Room Surveyor"""
    pass


class ConfigurationError(RoomSurveyorException):
    """Configuration error"""
    pass


class ModelLoadError(RoomSurveyorException):
    """Model loading error"""
    pass


class PreprocessingError(RoomSurveyorException):
    """Preprocessing error"""
    pass


class InsufficientDataError(PreprocessingError):
    """Insufficient input data"""
    pass


class QualityCheckError(PreprocessingError):
    """Quality check failed"""
    pass


class ProcessingError(RoomSurveyorException):
    """Processing error"""
    pass


class ReconstructionError(ProcessingError):
    """3D reconstruction error"""
    pass


class CalibrationError(ProcessingError):
    """Scale calibration error"""
    pass


class JobNotFoundError(RoomSurveyorException):
    """Job not found"""
    pass


class InvalidInputError(RoomSurveyorException):
    """Invalid input error"""
    pass
