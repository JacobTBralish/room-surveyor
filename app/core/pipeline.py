"""Main processing pipeline orchestration"""

import time
from typing import Dict, Any
import asyncio

from app.api.schemas import AnalysisRequest, RoomAnalysisResult
from app.config import get_settings
from app.core.job_manager import get_job_manager, JobState
from app.preprocessing.image import process_images
from app.preprocessing.video import process_video
from app.preprocessing.keyframe import select_keyframes
from app.processing.depth_estimation import estimate_depth_maps
from app.processing.reconstruction_3d import reconstruct_3d, generate_point_cloud_from_depth
from app.processing.object_detection import detect_objects
from app.processing.room_layout import extract_room_layout
from app.processing.scale_calibration import calibrate_scale, apply_scale_calibration
from app.processing.depth_scale_calibration import DepthScaleCalibrator
from app.processing.depth_scale_estimator import DepthScaleEstimator
from app.processing.spatial_analysis import analyze_spatial_relationships
from app.output.schema_generator import generate_output_schema
from app.utils.logging import get_logger

logger = get_logger("pipeline")


class RoomAnalysisPipeline:
    """Main room analysis pipeline"""

    def __init__(self, mode: str = "standard"):
        self.mode = mode
        self.settings = get_settings()
        self.mode_config = self.settings.processing.modes[mode]

    async def process(
        self,
        job_id: str,
        request: AnalysisRequest
    ) -> RoomAnalysisResult:
        """
        Process room analysis request

        Args:
            job_id: Job ID for tracking
            request: Analysis request

        Returns:
            Room analysis result
        """
        start_time = time.time()
        job_manager = get_job_manager()

        try:
            # Stage 1: Preprocessing
            logger.info("Stage 1: Preprocessing")
            job_manager.update_job(
                job_id,
                current_stage="Preprocessing",
                progress=10.0
            )

            keyframes = await self._preprocess_input(request)

            # Stage 2: Depth Estimation (produces pseudo-metric depth)
            logger.info("Stage 2: Depth Estimation")
            job_manager.update_job(
                job_id,
                current_stage="Depth Estimation",
                progress=20.0
            )

            depth_data = await asyncio.to_thread(estimate_depth_maps, keyframes)

            # Stage 3: Object Detection (moved earlier for depth scale refinement)
            logger.info("Stage 3: Object Detection")
            job_manager.update_job(
                job_id,
                current_stage="Object Detection",
                progress=35.0
            )

            detections = await asyncio.to_thread(detect_objects, keyframes)

            # Stage 4: Depth Scale Refinement using detected objects
            logger.info("Stage 4: Depth Scale Refinement")
            job_manager.update_job(
                job_id,
                current_stage="Depth Scale Refinement",
                progress=45.0
            )

            depth_scale_estimator = DepthScaleEstimator()
            depth_scale_result = await asyncio.to_thread(
                depth_scale_estimator.estimate_scale,
                detections,
                depth_data,
                keyframes
            )

            # Apply refined scale to depth maps only if significant and confident
            # With metric depth model, scale should be near 1.0; skip minor adjustments
            scale_factor = depth_scale_result['scale_factor']
            scale_confidence = depth_scale_result['confidence']
            if abs(scale_factor - 1.0) > 0.1 and scale_confidence > 0.5:
                logger.info(f"Applying depth scale factor: {depth_scale_result['scale_factor']:.3f}")
                depth_data = await asyncio.to_thread(
                    depth_scale_estimator.apply_scale_to_depth,
                    depth_data,
                    depth_scale_result['scale_factor']
                )

            # Compute 3D dimensions and positions AFTER scale correction
            # so backprojected sizes use the corrected depth maps
            detections = await asyncio.to_thread(
                depth_scale_estimator.compute_object_dimensions_3d,
                detections,
                depth_data,
                keyframes
            )

            # Stage 5: 3D Reconstruction (if enabled)
            if self.mode_config.enable_reconstruction and not self.mode_config.skip_reconstruction:
                logger.info("Stage 5: 3D Reconstruction")
                job_manager.update_job(
                    job_id,
                    current_stage="3D Reconstruction",
                    progress=55.0
                )

                reconstruction = await asyncio.to_thread(
                    reconstruct_3d,
                    keyframes,
                    depth_data
                )
            else:
                logger.info("Stage 5: Generating point cloud from depth (fast mode)")
                depth_result = await asyncio.to_thread(
                    generate_point_cloud_from_depth,
                    keyframes,
                    depth_data
                )
                reconstruction = {
                    "cameras": [],
                    "images": [],
                    "points": [],
                    "depth_points": depth_result['points'],
                    "per_frame_extents": depth_result['per_frame_extents']
                }

            # Stage 6: Room Layout Extraction
            logger.info("Stage 6: Room Layout Extraction")
            job_manager.update_job(
                job_id,
                current_stage="Room Layout Extraction",
                progress=65.0
            )

            # Get point cloud
            point_cloud = reconstruction.get('depth_points', [])
            if len(reconstruction.get('points', [])) > 0:
                # Use COLMAP points if available
                import numpy as np
                colmap_points = np.array([p['xyz'] for p in reconstruction['points']])
                if len(point_cloud) > 0:
                    point_cloud = np.vstack([point_cloud, colmap_points])
                else:
                    point_cloud = colmap_points

            per_frame_extents = reconstruction.get('per_frame_extents', [])
            layout = await asyncio.to_thread(
                extract_room_layout, point_cloud,
                per_frame_extents=per_frame_extents
            )

            # Reference measurement calibration (if provided)
            if request.references:
                horiz_scales = []
                ref_labels = []
                for ref in request.references:
                    dim = ref.dimension
                    ref_val = ref.value_meters
                    est_val = layout['dimensions'][dim]
                    if est_val <= 0:
                        continue
                    ref_labels.append(f'{dim}={ref_val}m')
                    if dim == 'height':
                        logger.info(f"Reference calibration: height={ref_val:.2f}m (estimated={est_val:.2f}m)")
                        layout['dimensions']['height'] = ref_val
                    else:
                        scale = ref_val / est_val
                        logger.info(f"Reference calibration: {dim}={ref_val:.2f}m, estimated={est_val:.2f}m, scale={scale:.3f}")
                        horiz_scales.append(scale)

                if horiz_scales:
                    avg_scale = sum(horiz_scales) / len(horiz_scales)
                    layout['dimensions']['width'] *= avg_scale
                    layout['dimensions']['length'] *= avg_scale
                    logger.info(f"Applied horizontal scale: {avg_scale:.3f}")

                calibration = {
                    'scale_factor': 1.0,
                    'method': 'reference_measurement',
                    'confidence': 0.95,
                    'reference_object': ', '.join(ref_labels)
                }
            else:
                # Stage 7: Final Scale Calibration
                logger.info("Stage 7: Final Scale Calibration")
                job_manager.update_job(
                    job_id,
                    current_stage="Scale Calibration",
                    progress=75.0
                )

                # Determine calibration strategy based on what data we have
                num_colmap_points = len(reconstruction.get('points', []))
                depth_scale_confidence = depth_scale_result.get('confidence', 0)

                # If depth scale estimation from objects was confident, use it directly
                if depth_scale_confidence >= 0.6:
                    logger.info(f"Using early depth scale calibration (confidence: {depth_scale_confidence:.2f})")
                    calibration = {
                        'scale_factor': 1.0,  # Already applied to depth maps
                        'method': f"object_priors ({depth_scale_result.get('num_objects', 0)} objects)",
                        'confidence': depth_scale_confidence,
                        'reference_object': 'detected_objects'
                    }
                elif num_colmap_points >= 1000:
                    # COLMAP succeeded, use standard calibration
                    logger.info("Using standard scale calibration (COLMAP succeeded)")
                    calibration = await asyncio.to_thread(
                        calibrate_scale,
                        detections,
                        layout
                    )
                else:
                    # Use depth-based calibration for refinement
                    logger.info("Using depth-based scale calibration for refinement")
                    depth_calibrator = DepthScaleCalibrator()
                    calibration = await asyncio.to_thread(
                        depth_calibrator.calibrate,
                        detections,
                        depth_data,
                        keyframes,
                        layout
                    )

                # Apply any additional calibration scale (if not already applied via depth scaling)
                if calibration.get('scale_factor', 1.0) != 1.0:
                    layout, detections = await asyncio.to_thread(
                        apply_scale_calibration,
                        layout,
                        detections,
                        calibration
                    )

                # Merge early depth scale info into calibration for output
                if depth_scale_result.get('num_objects', 0) > 0:
                    calibration['depth_scale_details'] = depth_scale_result

            # Stage 8: Spatial Analysis
            logger.info("Stage 8: Spatial Analysis")
            job_manager.update_job(
                job_id,
                current_stage="Spatial Analysis",
                progress=85.0
            )

            spatial_analysis = await asyncio.to_thread(
                analyze_spatial_relationships,
                detections,
                layout
            )

            # Use deduplicated detections from spatial analysis
            # (the dedup step filters out duplicate same-class objects by 3D proximity)
            deduped_detections = spatial_analysis.get('detections', detections)

            # Stage 9: Generate Output
            logger.info("Stage 9: Generating Output")
            job_manager.update_job(
                job_id,
                current_stage="Generating Output",
                progress=95.0
            )

            processing_time = time.time() - start_time

            result = await asyncio.to_thread(
                generate_output_schema,
                job_id=job_id,
                mode=self.mode,
                layout=layout,
                detections=deduped_detections,
                spatial_analysis=spatial_analysis,
                calibration=calibration,
                processing_time=processing_time,
                num_frames=len(keyframes)
            )

            logger.info(f"Pipeline completed in {processing_time:.2f}s")

            return result

        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            raise

    async def _preprocess_input(self, request: AnalysisRequest):
        """Preprocess input data"""
        if request.inputType == "images":
            # Process images
            keyframes = await asyncio.to_thread(
                process_images,
                [{"data": img.data, "format": img.format} for img in request.images],
                max_size=self.settings.processing.max_image_size,
                min_quality=30.0
            )

            # Select keyframes if too many
            target_count = self.mode_config.keyframe_count
            if len(keyframes) > target_count:
                keyframes = select_keyframes(
                    keyframes,
                    target_count=target_count,
                    min_quality=50.0
                )

        elif request.inputType == "video":
            # Process video
            keyframes = await asyncio.to_thread(
                process_video,
                video_data=request.video.data,
                video_format=request.video.format,
                frame_interval=self.settings.processing.video.frame_interval,
                max_frames=self.settings.processing.video.max_frames,
                target_keyframes=self.mode_config.keyframe_count,
                min_quality=30.0
            )

        else:
            raise ValueError(f"Unknown input type: {request.inputType}")

        logger.info(f"Preprocessed {len(keyframes)} keyframes")

        return keyframes


async def process_analysis_job(job_id: str, request: AnalysisRequest) -> RoomAnalysisResult:
    """
    Process analysis job (called by job manager)

    Args:
        job_id: Job ID
        request: Analysis request

    Returns:
        Analysis result
    """
    pipeline = RoomAnalysisPipeline(mode=request.mode)
    result = await pipeline.process(job_id, request)
    return result
