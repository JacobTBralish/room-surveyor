"""Object detection processing with segmentation"""

from typing import List, Dict, Any
import numpy as np

from app.preprocessing.keyframe import KeyFrame
from app.models.model_manager import get_model_manager
from app.models.detector import merge_detections_across_frames
from app.utils.logging import get_logger

logger = get_logger("processing.object_detection")


def detect_objects(keyframes: List[KeyFrame], use_segmentation: bool = True, return_per_frame: bool = False):
    """
    Detect objects in keyframes with optional segmentation

    Args:
        keyframes: List of keyframes
        use_segmentation: Whether to run SAM segmentation on detections

    Returns:
        List of merged detections with optional masks.
        If return_per_frame is True, returns (merged, per_frame_list) tuple.
    """
    logger.info(f"Detecting objects in {len(keyframes)} keyframes")

    # Classes to ignore (transient objects)
    IGNORED_CLASSES = {'person', 'people', 'human'}

    # Get detector model
    model_manager = get_model_manager()
    detector = model_manager.get_model("detector")

    # Get segmentation model if enabled
    segmentor = None
    if use_segmentation:
        try:
            segmentor = model_manager.get_model("segmentation")
            logger.info("SAM segmentation enabled for object detection")
        except Exception as e:
            logger.warning(f"Could not load segmentation model: {e}")
            segmentor = None

    # Detect objects in each frame
    frame_detections = []

    for i, keyframe in enumerate(keyframes):
        logger.info(f"Processing keyframe {i+1}/{len(keyframes)}")

        detections = detector.detect(keyframe.image)

        # Filter out ignored classes
        filtered_detections = [
            det for det in detections
            if det['class'].lower() not in IGNORED_CLASSES
        ]

        # Run segmentation on filtered detections
        if segmentor is not None and len(filtered_detections) > 0:
            filtered_detections = _segment_detections(
                keyframe.image,
                filtered_detections,
                segmentor
            )

        # Add frame index and image dimensions for later reference
        img_h, img_w = keyframe.image.shape[:2]
        for det in filtered_detections:
            det['frame_idx'] = i
            det['image_size'] = (img_w, img_h)

        frame_detections.append(filtered_detections)

        logger.info(f"Found {len(detections)} objects ({len(filtered_detections)} after filtering)")

    # Merge detections across frames
    merged_detections = merge_detections_across_frames(frame_detections, iou_threshold=0.5)

    logger.info(f"Merged to {len(merged_detections)} unique objects")

    if return_per_frame:
        return merged_detections, frame_detections
    return merged_detections


def _segment_detections(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    segmentor
) -> List[Dict[str, Any]]:
    """
    Run SAM segmentation on detected objects

    Args:
        image: Input image (BGR)
        detections: List of YOLO detections with bounding boxes
        segmentor: SAM segmentor instance

    Returns:
        Detections enhanced with segmentation masks
    """
    if not detections:
        return detections

    # Extract bounding boxes
    boxes = [det['bbox'] for det in detections]

    # Run segmentation
    try:
        seg_results = segmentor.segment_from_boxes(image, boxes)

        # Merge segmentation results into detections
        for det, seg in zip(detections, seg_results):
            det['mask'] = seg.get('mask')
            det['mask_area'] = seg.get('area', 0)
            det['mask_bbox'] = seg.get('bbox')
            det['mask_centroid'] = seg.get('centroid')
            det['seg_score'] = seg.get('score', 0.5)

            # Log mask quality
            if det['mask'] is not None:
                mask_coverage = det['mask_area'] / max(1, _bbox_area(det['bbox']))
                logger.debug(
                    f"  {det['class']}: mask covers {mask_coverage*100:.1f}% of bbox, "
                    f"seg_score={det['seg_score']:.2f}"
                )

    except Exception as e:
        logger.warning(f"Segmentation failed, using bounding boxes: {e}")
        # Fall back to bbox-based pseudo-masks
        for det in detections:
            det['mask'] = None
            det['mask_area'] = _bbox_area(det['bbox'])
            det['mask_centroid'] = _bbox_center(det['bbox'])
            det['seg_score'] = 0.0

    return detections


def _bbox_area(bbox: List[float]) -> float:
    """Calculate area of bounding box"""
    x1, y1, x2, y2 = bbox
    return max(0, (x2 - x1) * (y2 - y1))


def _bbox_center(bbox: List[float]) -> tuple:
    """Calculate center of bounding box"""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)
