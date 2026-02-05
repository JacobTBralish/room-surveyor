"""Job queue and state management"""

import asyncio
from typing import Dict, Optional, Callable, Any
from datetime import datetime
from uuid import uuid4
from enum import Enum
import traceback

from app.api.schemas import JobStatus, JobResult, RoomAnalysisResult
from app.core.exceptions import JobNotFoundError
from app.utils.logging import get_logger

logger = get_logger("job_manager")


class JobState(str, Enum):
    """Job states"""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Job:
    """Job container"""

    def __init__(self, job_id: str, mode: str):
        self.job_id = job_id
        self.mode = mode
        self.status = JobState.QUEUED
        self.progress = 0.0
        self.current_stage: Optional[str] = None
        self.result: Optional[RoomAnalysisResult] = None
        self.error: Optional[str] = None
        self.created_at = datetime.utcnow()
        self.updated_at = datetime.utcnow()
        self.estimated_completion_seconds: Optional[int] = None

    def update(
        self,
        status: Optional[JobState] = None,
        progress: Optional[float] = None,
        current_stage: Optional[str] = None,
        result: Optional[RoomAnalysisResult] = None,
        error: Optional[str] = None,
        estimated_completion_seconds: Optional[int] = None
    ):
        """Update job state"""
        if status is not None:
            self.status = status
        if progress is not None:
            self.progress = progress
        if current_stage is not None:
            self.current_stage = current_stage
        if result is not None:
            self.result = result
        if error is not None:
            self.error = error
        if estimated_completion_seconds is not None:
            self.estimated_completion_seconds = estimated_completion_seconds
        self.updated_at = datetime.utcnow()

    def to_status(self) -> JobStatus:
        """Convert to JobStatus schema"""
        return JobStatus(
            jobId=self.job_id,
            status=self.status.value,
            progress=self.progress,
            currentStage=self.current_stage,
            estimatedCompletionSeconds=self.estimated_completion_seconds,
            progressUrl=f"/api/v1/analyze/{self.job_id}",
            createdAt=self.created_at,
            updatedAt=self.updated_at
        )

    def to_result(self) -> JobResult:
        """Convert to JobResult schema"""
        return JobResult(
            jobId=self.job_id,
            status=self.status.value,
            progress=self.progress,
            currentStage=self.current_stage,
            estimatedCompletionSeconds=self.estimated_completion_seconds,
            progressUrl=f"/api/v1/analyze/{self.job_id}",
            createdAt=self.created_at,
            updatedAt=self.updated_at,
            result=self.result,
            error=self.error
        )


class JobManager:
    """Manage analysis jobs"""

    def __init__(self):
        self.jobs: Dict[str, Job] = {}
        self.processing_task: Optional[asyncio.Task] = None

    def create_job(self, mode: str, estimated_time: int) -> Job:
        """
        Create a new job

        Args:
            mode: Processing mode
            estimated_time: Estimated completion time in seconds

        Returns:
            Created job
        """
        job_id = str(uuid4())
        job = Job(job_id=job_id, mode=mode)
        job.estimated_completion_seconds = estimated_time
        self.jobs[job_id] = job
        logger.info(f"Created job {job_id} with mode {mode}")
        return job

    def get_job(self, job_id: str) -> Job:
        """
        Get job by ID

        Args:
            job_id: Job ID

        Returns:
            Job instance

        Raises:
            JobNotFoundError: If job not found
        """
        if job_id not in self.jobs:
            raise JobNotFoundError(f"Job {job_id} not found")
        return self.jobs[job_id]

    def update_job(
        self,
        job_id: str,
        status: Optional[JobState] = None,
        progress: Optional[float] = None,
        current_stage: Optional[str] = None,
        result: Optional[RoomAnalysisResult] = None,
        error: Optional[str] = None
    ):
        """Update job state"""
        job = self.get_job(job_id)
        job.update(
            status=status,
            progress=progress,
            current_stage=current_stage,
            result=result,
            error=error
        )
        logger.info(
            f"Updated job {job_id}: status={status}, progress={progress}, stage={current_stage}"
        )

    async def process_job(
        self,
        job_id: str,
        processing_func: Callable,
        *args,
        **kwargs
    ):
        """
        Process a job asynchronously

        Args:
            job_id: Job ID
            processing_func: Processing function to call
            *args: Positional arguments for processing function
            **kwargs: Keyword arguments for processing function
        """
        try:
            job = self.get_job(job_id)
            job.update(status=JobState.PROCESSING, progress=0.0)

            logger.info(f"Starting processing for job {job_id}")

            # Call processing function
            result = await processing_func(job_id, *args, **kwargs)

            # Update job with result
            job.update(
                status=JobState.COMPLETED,
                progress=100.0,
                result=result,
                current_stage="Completed"
            )
            logger.info(f"Completed job {job_id}")

        except Exception as e:
            logger.error(f"Error processing job {job_id}: {str(e)}")
            logger.error(traceback.format_exc())
            job = self.get_job(job_id)
            job.update(
                status=JobState.FAILED,
                error=str(e),
                current_stage="Failed"
            )

    def start_background_job(
        self,
        job_id: str,
        processing_func: Callable,
        *args,
        **kwargs
    ) -> asyncio.Task:
        """
        Start a background job

        Args:
            job_id: Job ID
            processing_func: Processing function to call
            *args: Positional arguments for processing function
            **kwargs: Keyword arguments for processing function

        Returns:
            Background task
        """
        task = asyncio.create_task(
            self.process_job(job_id, processing_func, *args, **kwargs)
        )
        return task


# Global job manager instance
_job_manager: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    """Get global job manager instance"""
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager
