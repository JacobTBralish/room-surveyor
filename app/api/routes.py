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
            if not request.video:
                raise InvalidInputError("Video data is required")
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

    gpu_available = torch.cuda.is_available()

    return HealthCheck(
        status="healthy",
        version=__version__,
        models_loaded=False,  # Will be updated when models are loaded
        gpu_available=gpu_available
    )
