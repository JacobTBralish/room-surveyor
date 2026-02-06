"""Advanced scale calibration using depth maps and multiple cues"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2

from app.utils.logging import get_logger

logger = get_logger("processing.depth_scale_calibration")


class DepthScaleCalibrator:
    """
    Advanced scale calibration using depth cues

    Methods:
    1. Object-based: Project detected objects to 3D using depth, compare to known sizes
    2. Vanishing points: Use perspective geometry to estimate scale
    3. Floor-ceiling: Use vertical extent and typical ceiling heights
    """

    def __init__(self):
        # Known object dimensions (in meters)
        self.object_priors = {
            "door": {"height": 2.0, "width": 0.9, "confidence": 0.9},
            "dining table": {"length": 1.8, "width": 0.9, "height": 0.75, "confidence": 0.7},
            "table": {"length": 1.2, "width": 0.7, "height": 0.75, "confidence": 0.6},
            "chair": {"height": 0.9, "width": 0.5, "depth": 0.5, "confidence": 0.5},
            "desk": {"length": 1.5, "width": 0.75, "height": 0.75, "confidence": 0.6},
            "bed": {"length": 2.0, "width": 1.6, "height": 0.5, "confidence": 0.7},
            "couch": {"length": 2.1, "width": 0.9, "height": 0.85, "confidence": 0.6},
            "tv": {"height": 0.7, "width": 1.2, "confidence": 0.4},
            "refrigerator": {"height": 1.7, "width": 0.7, "depth": 0.7, "confidence": 0.8},
        }

    def calibrate(
        self,
        detections: List[Dict[str, Any]],
        depth_data: List[Dict[str, Any]],
        keyframes: List[Any],
        layout: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calibrate scale using multiple depth cues

        Args:
            detections: Detected objects with 2D bounding boxes
            depth_data: Depth maps for each frame
            keyframes: Image keyframes
            layout: Extracted room layout (3D point cloud based)

        Returns:
            Calibration result with scale factor and confidence
        """
        logger.info("Starting advanced depth-based scale calibration")

        scale_estimates = []

        # Method 1: Object-based calibration (most reliable)
        object_scale = self._calibrate_from_objects(
            detections, depth_data, keyframes
        )
        if object_scale:
            scale_estimates.append(object_scale)
            logger.info(f"Object-based scale: {object_scale['scale']:.3f} (conf: {object_scale['confidence']:.2f})")

        # Method 2: Floor-ceiling calibration
        floor_ceiling_scale = self._calibrate_from_floor_ceiling(
            layout, depth_data, keyframes
        )
        if floor_ceiling_scale:
            scale_estimates.append(floor_ceiling_scale)
            logger.info(f"Floor-ceiling scale: {floor_ceiling_scale['scale']:.3f} (conf: {floor_ceiling_scale['confidence']:.2f})")

        # Method 3: Vanishing point calibration (if available)
        # TODO: Implement vanishing point detection

        # Combine estimates (weighted by confidence)
        if not scale_estimates:
            logger.warning("No scale estimates available, using fallback")
            return self._fallback_calibration(layout)

        # Weighted average
        total_weight = sum(est['confidence'] for est in scale_estimates)
        weighted_scale = sum(
            est['scale'] * est['confidence'] for est in scale_estimates
        ) / total_weight

        avg_confidence = total_weight / len(scale_estimates)

        logger.info(f"Combined scale factor: {weighted_scale:.3f} (confidence: {avg_confidence:.2f})")

        # Verify scale is reasonable
        layout_dims = layout.get('dimensions', {})
        if layout_dims:
            final_width = layout_dims.get('width', 0) * weighted_scale
            final_length = layout_dims.get('length', 0) * weighted_scale
            final_height = layout_dims.get('height', 0) * weighted_scale

            logger.info(f"Calibrated dimensions: {final_width:.2f}m x {final_length:.2f}m x {final_height:.2f}m")
            logger.info(f"Calibrated dimensions: {final_width*3.281:.1f}ft x {final_length*3.281:.1f}ft x {final_height*3.281:.1f}ft")

            # Sanity check
            if not (1.5 < final_width < 30 and 1.5 < final_length < 30 and 2.0 < final_height < 6):
                logger.warning("Calibrated dimensions outside reasonable range, reducing confidence")
                avg_confidence *= 0.5

        return {
            "scale_factor": float(weighted_scale),
            "method": "depth_multi_cue",
            "confidence": float(avg_confidence),
            "estimates": scale_estimates
        }

    def _calibrate_from_objects(
        self,
        detections: List[Dict[str, Any]],
        depth_data: List[Dict[str, Any]],
        keyframes: List[Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Calibrate by projecting detected objects to 3D using depth maps
        """
        object_scales = []

        # Group detections by frame
        # For now, assume detections are merged across frames
        # We need to track which frame each detection came from

        for det in detections:
            obj_class = det.get('class', '').lower()

            # Check if we have priors for this object
            if obj_class not in self.object_priors:
                continue

            prior = self.object_priors[obj_class]

            # Get 2D bounding box (in pixels)
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue

            x1, y1, x2, y2 = bbox
            bbox_width_px = x2 - x1
            bbox_height_px = y2 - y1
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # TODO: Need to know which frame this detection is from
            # For now, use the first frame/depth map
            if not depth_data or not keyframes:
                continue

            depth_map = depth_data[0]['depth_map']
            image = keyframes[0].image

            # Get depth at object center
            h, w = depth_map.shape
            cx_norm = int(center_x * w / image.shape[1]) if image.shape[1] > 0 else int(w / 2)
            cy_norm = int(center_y * h / image.shape[0]) if image.shape[0] > 0 else int(h / 2)

            cx_norm = np.clip(cx_norm, 0, w - 1)
            cy_norm = np.clip(cy_norm, 0, h - 1)

            depth_at_object = depth_map[cy_norm, cx_norm]

            if depth_at_object <= 0:
                continue

            # Estimate focal length (in pixels)
            # Use keyframe's EXIF focal length if available, else 0.7 * width
            if hasattr(keyframes[0], 'focal_length') and keyframes[0].focal_length:
                focal_length_px = keyframes[0].focal_length * image.shape[1] / 36.0
            else:
                focal_length_px = image.shape[1] * 0.7

            # Project bbox to 3D (simple pinhole camera model)
            # Real-world width: width_real = (bbox_width_px * depth) / focal_length
            object_width_3d = (bbox_width_px * depth_at_object) / focal_length_px
            object_height_3d = (bbox_height_px * depth_at_object) / focal_length_px

            # Calculate scale factors
            # scale = real_world_size_meters / reconstruction_size
            scales_for_object = []

            if 'width' in prior and object_width_3d > 0:
                scale_from_width = prior['width'] / object_width_3d
                scales_for_object.append(('width', scale_from_width))

            if 'height' in prior and object_height_3d > 0:
                scale_from_height = prior['height'] / object_height_3d
                scales_for_object.append(('height', scale_from_height))

            if scales_for_object:
                # Average scales for this object
                avg_scale = np.mean([s[1] for s in scales_for_object])
                confidence = prior['confidence'] * det.get('confidence', 0.5)

                object_scales.append({
                    'object': obj_class,
                    'scale': avg_scale,
                    'confidence': confidence,
                    'depth': float(depth_at_object),
                    'size_3d': (float(object_width_3d), float(object_height_3d))
                })

                logger.info(
                    f"  {obj_class}: scale={avg_scale:.3f}, "
                    f"3D size=({object_width_3d:.3f}m, {object_height_3d:.3f}m), "
                    f"depth={depth_at_object:.3f}"
                )

        if not object_scales:
            logger.info("No suitable objects found for scale calibration")
            return None

        # Weighted average of object scales
        total_confidence = sum(obj['confidence'] for obj in object_scales)
        if total_confidence == 0:
            return None

        weighted_scale = sum(
            obj['scale'] * obj['confidence'] for obj in object_scales
        ) / total_confidence

        avg_confidence = total_confidence / len(object_scales)

        # Filter outliers (scales that differ significantly from median)
        scales_array = np.array([obj['scale'] for obj in object_scales])
        median_scale = np.median(scales_array)
        mad = np.median(np.abs(scales_array - median_scale))

        # Keep scales within 2 MAD of median
        filtered_scales = [
            obj for obj in object_scales
            if abs(obj['scale'] - median_scale) < 2 * (mad + 1e-6)
        ]

        if filtered_scales:
            total_confidence = sum(obj['confidence'] for obj in filtered_scales)
            weighted_scale = sum(
                obj['scale'] * obj['confidence'] for obj in filtered_scales
            ) / total_confidence
            avg_confidence = total_confidence / len(filtered_scales)

            logger.info(f"Filtered {len(object_scales) - len(filtered_scales)} outliers")

        return {
            'scale': weighted_scale,
            'confidence': avg_confidence,
            'method': 'object_depth_projection',
            'num_objects': len(filtered_scales)
        }

    def _calibrate_from_floor_ceiling(
        self,
        layout: Dict[str, Any],
        depth_data: List[Dict[str, Any]],
        keyframes: List[Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Calibrate using floor-to-ceiling height and typical room heights
        """
        dimensions = layout.get('dimensions', {})
        height_3d = dimensions.get('height', 0)

        if height_3d <= 0:
            return None

        # Estimate typical ceiling height based on room proportions
        width_3d = dimensions.get('width', 0)
        length_3d = dimensions.get('length', 0)

        if width_3d > 0 and length_3d > 0:
            floor_area_3d = width_3d * length_3d
            height_ratio = height_3d / np.sqrt(floor_area_3d)

            # Estimate ceiling height based on proportions
            if height_ratio > 0.8:
                typical_height_m = 3.5  # High ceiling
                confidence = 0.5
            elif height_ratio > 0.6:
                typical_height_m = 3.0  # Above average
                confidence = 0.55
            elif height_ratio > 0.4:
                typical_height_m = 2.7  # Standard
                confidence = 0.6
            else:
                typical_height_m = 2.4  # Low ceiling
                confidence = 0.55

            scale = typical_height_m / height_3d

            return {
                'scale': scale,
                'confidence': confidence,
                'method': 'floor_ceiling_height',
                'height_ratio': float(height_ratio)
            }

        # Fallback: use standard ceiling height
        typical_height_m = 2.7
        scale = typical_height_m / height_3d

        return {
            'scale': scale,
            'confidence': 0.4,
            'method': 'floor_ceiling_height_simple'
        }

    def _fallback_calibration(self, layout: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fallback calibration when no other methods work
        """
        dimensions = layout.get('dimensions', {})
        height_3d = dimensions.get('height', 1.0)

        # Assume standard 2.7m ceiling
        scale = 2.7 / height_3d if height_3d > 0 else 1.0

        return {
            "scale_factor": float(scale),
            "method": "fallback",
            "confidence": 0.3,
            "estimates": []
        }
