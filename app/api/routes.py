"""API route definitions"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import Dict, Any

from app.api.schemas import (
    AnalysisRequest,
    JobResponse,
    JobResult,
    HealthCheck
)
from app.core.job_manager import get_job_manager, JobState
from app.core.exceptions import JobNotFoundError, InvalidInputError
from app.utils.logging import get_logger
from app.config import get_settings
import torch

logger = get_logger("api.routes")

router = APIRouter()


def get_estimated_time(mode: str) -> int:
    """Get estimated completion time for mode"""
    settings = get_settings()
    mode_config = settings.processing.modes.get(mode)
    if mode_config:
        return mode_config.max_time_seconds
    return 60  # Default


@router.post("/analyze", response_model=JobResponse)
async def create_analysis(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks
) -> JobResponse:
    """
    Start a new room analysis job

    Args:
        request: Analysis request
        background_tasks: FastAPI background tasks

    Returns:
        Job creation response
    """
    try:
        # Validate input
        if request.inputType == "images":
            if not request.images or len(request.images) < 4:
                raise InvalidInputError("At least 4 images are required")
            if len(request.images) > 20:
                raise InvalidInputError("Maximum 20 images allowed")
        elif request.inputType == "video":
            if not request.video and not request.videos:
                raise InvalidInputError("Video data is required (provide 'video' or 'videos')")
            if request.videos and len(request.videos) > 4:
                raise InvalidInputError("Maximum 4 video passes allowed")
        else:
            raise InvalidInputError(f"Invalid input type: {request.inputType}")

        # Create job
        job_manager = get_job_manager()
        estimated_time = get_estimated_time(request.mode)
        job = job_manager.create_job(mode=request.mode, estimated_time=estimated_time)

        # Import here to avoid circular imports
        from app.core.pipeline import process_analysis_job

        # Start background processing
        background_tasks.add_task(
            job_manager.process_job,
            job.job_id,
            process_analysis_job,
            request
        )

        logger.info(f"Created job {job.job_id} with mode {request.mode}")

        return JobResponse(
            jobId=job.job_id,
            status=job.status.value,
            estimatedCompletionSeconds=estimated_time,
            progressUrl=f"/api/v1/analyze/{job.job_id}",
            createdAt=job.created_at,
            updatedAt=job.updated_at
        )

    except InvalidInputError as e:
        logger.error(f"Invalid input: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating analysis job: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/analyze/{job_id}", response_model=JobResult)
async def get_analysis_result(job_id: str) -> JobResult:
    """
    Get analysis job status and result

    Args:
        job_id: Job ID

    Returns:
        Job result
    """
    try:
        job_manager = get_job_manager()
        job = job_manager.get_job(job_id)

        return job.to_result()

    except JobNotFoundError as e:
        logger.error(f"Job not found: {job_id}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting job result: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/analyze/{job_id}/progress", response_model=Dict[str, Any])
async def get_analysis_progress(job_id: str) -> Dict[str, Any]:
    """
    Get analysis job progress

    Args:
        job_id: Job ID

    Returns:
        Progress information
    """
    try:
        job_manager = get_job_manager()
        job = job_manager.get_job(job_id)

        return {
            "jobId": job.job_id,
            "status": job.status.value,
            "progress": job.progress,
            "currentStage": job.current_stage,
            "updatedAt": job.updated_at.isoformat()
        }

    except JobNotFoundError as e:
        logger.error(f"Job not found: {job_id}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting job progress: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/health", response_model=HealthCheck)
async def health_check() -> HealthCheck:
    """
    Health check endpoint

    Returns:
        Health status
    """
    from app import __version__
    from app.models.model_manager import get_model_manager

    gpu_available = torch.cuda.is_available()
    model_manager = get_model_manager()
    models_loaded = len(model_manager.models) > 0

    return HealthCheck(
        status="healthy",
        version=__version__,
        models_loaded=models_loaded,
        gpu_available=gpu_available
    )


@router.get("/models", response_model=Dict[str, Any])
async def get_models_status() -> Dict[str, Any]:
    """
    Get status of loaded models and GPU memory usage

    Returns:
        Model status and memory info
    """
    from app.models.model_manager import get_model_manager

    model_manager = get_model_manager()
    memory_info = model_manager.get_memory_info()

    return {
        "loaded_models": list(model_manager.models.keys()),
        "memory": {
            "allocated_gb": round(memory_info["allocated_gb"], 2),
            "reserved_gb": round(memory_info["reserved_gb"], 2),
            "total_gb": round(memory_info["total_gb"], 2),
            "free_gb": round(memory_info["total_gb"] - memory_info["allocated_gb"], 2)
        },
        "device": str(model_manager.device)
    }


@router.post("/models/unload", response_model=Dict[str, Any])
async def unload_models(model_type: str = None) -> Dict[str, Any]:
    """
    Unload models from GPU memory

    Args:
        model_type: Specific model to unload (depth, detector, segmentation, reconstruction)
                   If not specified, unloads all models

    Returns:
        Status message and memory info
    """
    from app.models.model_manager import get_model_manager

    model_manager = get_model_manager()

    # Get memory before unload
    memory_before = model_manager.get_memory_info()

    if model_type:
        if model_type not in model_manager.models:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_type}' is not loaded. Loaded models: {list(model_manager.models.keys())}"
            )
        model_manager.unload_model(model_type)
        message = f"Unloaded {model_type} model"
    else:
        unloaded = list(model_manager.models.keys())
        model_manager.unload_all()
        message = f"Unloaded all models: {unloaded}" if unloaded else "No models were loaded"

    # Get memory after unload
    memory_after = model_manager.get_memory_info()

    logger.info(message)

    return {
        "message": message,
        "memory_freed_gb": round(memory_before["allocated_gb"] - memory_after["allocated_gb"], 2),
        "memory": {
            "allocated_gb": round(memory_after["allocated_gb"], 2),
            "reserved_gb": round(memory_after["reserved_gb"], 2),
            "total_gb": round(memory_after["total_gb"], 2),
            "free_gb": round(memory_after["total_gb"] - memory_after["allocated_gb"], 2)
        },
        "remaining_models": list(model_manager.models.keys())
    }


@router.post("/models/load", response_model=Dict[str, Any])
async def load_model(model_type: str) -> Dict[str, Any]:
    """
    Load a specific model

    Args:
        model_type: Model to load (depth, detector, segmentation, reconstruction)

    Returns:
        Status message and memory info
    """
    from app.models.model_manager import get_model_manager

    valid_types = ["depth", "detector", "segmentation", "reconstruction"]
    if model_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model type '{model_type}'. Valid types: {valid_types}"
        )

    model_manager = get_model_manager()

    # Get memory before load
    memory_before = model_manager.get_memory_info()

    try:
        model_manager.get_model(model_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load {model_type}: {str(e)}")

    # Get memory after load
    memory_after = model_manager.get_memory_info()

    message = f"Loaded {model_type} model"
    logger.info(message)

    return {
        "message": message,
        "memory_used_gb": round(memory_after["allocated_gb"] - memory_before["allocated_gb"], 2),
        "memory": {
            "allocated_gb": round(memory_after["allocated_gb"], 2),
            "reserved_gb": round(memory_after["reserved_gb"], 2),
            "total_gb": round(memory_after["total_gb"], 2),
            "free_gb": round(memory_after["total_gb"] - memory_after["allocated_gb"], 2)
        },
        "loaded_models": list(model_manager.models.keys())
    }
