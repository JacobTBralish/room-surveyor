"""
Early depth scale estimation using detected objects and known priors.

This module estimates the correct metric scale for depth maps BEFORE
generating point clouds, improving overall calibration accuracy.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from app.utils.logging import get_logger

logger = get_logger("processing.depth_scale_estimator")


# Known object dimensions in meters (real-world measurements)
OBJECT_PRIORS = {
    # Doors - very reliable reference
    "door": {
        "height": 2.03,  # Standard US door: 80 inches
        "width": 0.91,   # Standard US door: 36 inches
        "confidence": 0.95,
        "use_dimension": "height"  # Height is most reliable
    },
    # Tables
    "dining table": {
        "height": 0.75,
        "length": 1.8,
        "width": 0.9,
        "confidence": 0.75,
        "use_dimension": "height"
    },
    "table": {
        "height": 0.75,
        "confidence": 0.65,
        "use_dimension": "height"
    },
    "desk": {
        "height": 0.75,
        "confidence": 0.70,
        "use_dimension": "height"
    },
    # Chairs
    "chair": {
        "height": 0.85,  # Seat back height from floor
        "seat_height": 0.45,
        "width": 0.45,
        "confidence": 0.60,
        "use_dimension": "height"
    },
    "office chair": {
        "height": 1.0,
        "confidence": 0.55,
        "use_dimension": "height"
    },
    # Appliances
    "refrigerator": {
        "height": 1.7,
        "width": 0.75,
        "confidence": 0.80,
        "use_dimension": "height"
    },
    "tv": {
        "height": 0.6,
        "width": 1.2,
        "confidence": 0.50,  # TV sizes vary a lot
        "use_dimension": "width"
    },
    "monitor": {
        "height": 0.35,
        "width": 0.55,
        "confidence": 0.45,
        "use_dimension": "width"
    },
    # Other
    "bed": {
        "height": 0.55,  # Mattress top from floor
        "length": 2.0,
        "width": 1.5,
        "confidence": 0.70,
        "use_dimension": "height"
    },
    "couch": {
        "height": 0.85,
        "length": 2.0,
        "confidence": 0.65,
        "use_dimension": "height"
    },
    "sofa": {
        "height": 0.85,
        "length": 2.0,
        "confidence": 0.65,
        "use_dimension": "height"
    },
}


class DepthScaleEstimator:
    """
    Estimates the correct metric scale for depth maps using detected objects.

    This class analyzes detected objects in images, compares their projected
    3D sizes (using depth maps) against known real-world dimensions, and
    computes a scale factor to convert relative depth to metric depth.
    """

    def __init__(self, object_priors: Dict[str, Dict] = None):
        self.object_priors = object_priors or OBJECT_PRIORS

    def estimate_scale(
        self,
        detections: List[Dict[str, Any]],
        depth_data: List[Dict[str, Any]],
        keyframes: List[Any],
        initial_scale: float = 1.0
    ) -> Dict[str, Any]:
        """
        Estimate depth scale factor using detected objects.

        Args:
            detections: List of detected objects with bounding boxes
            depth_data: Depth maps for each frame
            keyframes: Image keyframes
            initial_scale: Initial scale estimate (default 1.0)

        Returns:
            Dictionary with:
                - scale_factor: Estimated scale to convert depth to meters
                - confidence: Confidence in the estimate (0-1)
                - method: Method used for estimation
                - details: Detailed per-object estimates
        """
        if not detections or not depth_data or not keyframes:
            logger.warning("Insufficient data for scale estimation")
            return self._default_result(initial_scale)

        logger.info(f"Estimating depth scale from {len(detections)} detections")

        scale_estimates = []

        for det in detections:
            obj_class = det.get('class', '').lower()

            # Skip if no prior for this object
            if obj_class not in self.object_priors:
                continue

            prior = self.object_priors[obj_class]

            # Get bounding box
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue

            x1, y1, x2, y2 = bbox
            bbox_width = x2 - x1
            bbox_height = y2 - y1

            # Skip tiny detections
            if bbox_width < 20 or bbox_height < 20:
                continue

            # Skip low-confidence detections for calibration
            det_confidence = det.get('confidence', 0.5)
            if det_confidence < 0.6:
                continue

            # Get frame index (default to 0 if not specified)
            frame_idx = det.get('frame_idx', 0)
            if frame_idx >= len(depth_data) or frame_idx >= len(keyframes):
                frame_idx = 0

            depth_map = depth_data[frame_idx]['depth_map']
            image = keyframes[frame_idx].image
            img_h, img_w = image.shape[:2]
            depth_h, depth_w = depth_map.shape

            # Scale bbox to depth map resolution
            scale_x = depth_w / img_w
            scale_y = depth_h / img_h

            bbox_x1 = int(x1 * scale_x)
            bbox_y1 = int(y1 * scale_y)
            bbox_x2 = int(x2 * scale_x)
            bbox_y2 = int(y2 * scale_y)

            # Clip to valid range
            bbox_x1 = max(0, min(bbox_x1, depth_w - 1))
            bbox_x2 = max(0, min(bbox_x2, depth_w - 1))
            bbox_y1 = max(0, min(bbox_y1, depth_h - 1))
            bbox_y2 = max(0, min(bbox_y2, depth_h - 1))

            if bbox_x2 <= bbox_x1 or bbox_y2 <= bbox_y1:
                continue

            # Get depth at object - prefer mask if available, otherwise use bbox
            mask = det.get('mask')
            if mask is not None and mask.size > 0:
                # Use segmentation mask for precise depth sampling
                # Resize mask if needed to match depth map
                mask_h, mask_w = mask.shape
                if mask_h != depth_h or mask_w != depth_w:
                    import cv2
                    mask_resized = cv2.resize(
                        mask.astype(np.uint8),
                        (depth_w, depth_h),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                else:
                    mask_resized = mask

                # Get depth values only within the mask
                object_depth_values = depth_map[mask_resized]
                if object_depth_values.size == 0:
                    # Fallback to bbox if mask is empty at this resolution
                    object_depth_region = depth_map[bbox_y1:bbox_y2, bbox_x1:bbox_x2]
                    if object_depth_region.size == 0:
                        continue
                    object_depth = np.median(object_depth_region)
                    logger.debug(f"  {obj_class}: mask empty at depth resolution, using bbox")
                else:
                    # Use median of mask pixels (robust to outliers)
                    object_depth = np.median(object_depth_values)
                    logger.debug(
                        f"  {obj_class}: using mask depth ({object_depth_values.size} pixels, "
                        f"depth={object_depth:.2f}m)"
                    )
            else:
                # Fallback: use bounding box region
                object_depth_region = depth_map[bbox_y1:bbox_y2, bbox_x1:bbox_x2]
                if object_depth_region.size == 0:
                    continue
                object_depth = np.median(object_depth_region)
                logger.debug(f"  {obj_class}: no mask, using bbox depth ({object_depth:.2f}m)")

            if object_depth <= 0.1:  # Too close, unreliable
                continue

            # Estimate camera focal length
            fx = img_w * 0.7  # Approximate for typical FOV

            # Get object pixel dimensions - prefer mask if available
            # Mask gives more accurate object extent than bounding box
            mask_bbox = det.get('mask_bbox')
            if mask is not None and mask_bbox is not None:
                # Use mask's actual bounding box for dimensions
                m_x1, m_y1, m_x2, m_y2 = mask_bbox
                pixel_width = m_x2 - m_x1
                pixel_height = m_y2 - m_y1
                logger.debug(f"  {obj_class}: using mask dimensions {pixel_width}x{pixel_height}px")
            else:
                # Use detection bounding box
                pixel_width = bbox_width
                pixel_height = bbox_height

            # Project dimensions to 3D at the object's depth
            # 3D_size = (pixel_size * depth) / focal_length
            projected_width = (pixel_width * object_depth) / fx
            projected_height = (pixel_height * object_depth) / fx

            # Get expected real-world dimension
            use_dim = prior.get('use_dimension', 'height')
            if use_dim == 'height' and 'height' in prior:
                real_size = prior['height']
                projected_size = projected_height
            elif use_dim == 'width' and 'width' in prior:
                real_size = prior['width']
                projected_size = projected_width
            elif 'height' in prior:
                real_size = prior['height']
                projected_size = projected_height
            elif 'width' in prior:
                real_size = prior['width']
                projected_size = projected_width
            else:
                continue

            if projected_size <= 0:
                continue

            # Calculate scale factor: real_size = projected_size * scale
            scale = real_size / projected_size

            # Sanity check - with metric depth model, scale should be near 1.0
            if not (0.3 < scale < 3.0):
                logger.debug(f"Rejecting outlier scale {scale:.2f} for {obj_class}")
                continue

            # Weight by detection confidence and object prior confidence
            det_confidence = det.get('confidence', 0.5)
            prior_confidence = prior.get('confidence', 0.5)
            combined_confidence = det_confidence * prior_confidence

            scale_estimates.append({
                'object': obj_class,
                'scale': scale,
                'confidence': combined_confidence,
                'depth': object_depth,
                'projected_size': projected_size,
                'real_size': real_size,
                'dimension': use_dim
            })

            logger.info(
                f"  {obj_class}: scale={scale:.3f}, "
                f"depth={object_depth:.2f}m, "
                f"projected_{use_dim}={projected_size:.2f}m, "
                f"real_{use_dim}={real_size:.2f}m"
            )

        if not scale_estimates:
            logger.warning("No valid scale estimates from objects")
            return self._default_result(initial_scale)

        # Combine estimates using weighted average
        return self._combine_estimates(scale_estimates)

    def _combine_estimates(
        self,
        estimates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Combine multiple scale estimates into a single result."""

        # Use robust estimation: filter outliers using median
        scales = np.array([e['scale'] for e in estimates])
        confidences = np.array([e['confidence'] for e in estimates])

        median_scale = np.median(scales)
        mad = np.median(np.abs(scales - median_scale))  # Median absolute deviation

        # Keep estimates within 2 MAD of median
        threshold = max(2 * mad, 0.3)  # At least 0.3 tolerance
        inlier_mask = np.abs(scales - median_scale) < threshold

        if inlier_mask.sum() == 0:
            # No inliers, use all estimates
            inlier_mask = np.ones(len(scales), dtype=bool)

        filtered_scales = scales[inlier_mask]
        filtered_confidences = confidences[inlier_mask]
        filtered_estimates = [e for e, m in zip(estimates, inlier_mask) if m]

        # Weighted average
        total_confidence = filtered_confidences.sum()
        if total_confidence > 0:
            weighted_scale = (filtered_scales * filtered_confidences).sum() / total_confidence
            avg_confidence = total_confidence / len(filtered_confidences)
        else:
            weighted_scale = np.median(filtered_scales)
            avg_confidence = 0.3

        # Boost confidence if multiple objects agree
        if len(filtered_estimates) >= 3:
            avg_confidence = min(avg_confidence * 1.2, 0.95)
        elif len(filtered_estimates) >= 2:
            avg_confidence = min(avg_confidence * 1.1, 0.90)

        # Boost confidence if metric model scale is near 1.0 (confirms accuracy)
        if 0.8 < weighted_scale < 1.2:
            avg_confidence = min(avg_confidence * 1.15, 0.95)

        # Check consistency (low variance = more confident)
        if len(filtered_scales) > 1:
            cv = np.std(filtered_scales) / np.mean(filtered_scales)  # Coefficient of variation
            if cv < 0.1:  # Very consistent
                avg_confidence = min(avg_confidence * 1.2, 0.95)
            elif cv > 0.5:  # High variation, reduce confidence
                avg_confidence *= 0.7

        num_rejected = len(scales) - len(filtered_scales)
        if num_rejected > 0:
            logger.info(f"Filtered {num_rejected} outlier estimates")

        logger.info(
            f"Combined scale: {weighted_scale:.3f} "
            f"(confidence: {avg_confidence:.2f}, "
            f"from {len(filtered_estimates)} objects)"
        )

        return {
            'scale_factor': float(weighted_scale),
            'confidence': float(avg_confidence),
            'method': 'object_priors',
            'num_objects': len(filtered_estimates),
            'details': filtered_estimates
        }

    def _default_result(self, initial_scale: float) -> Dict[str, Any]:
        """Return default result when estimation fails."""
        return {
            'scale_factor': initial_scale,
            'confidence': 0.3,
            'method': 'default',
            'num_objects': 0,
            'details': []
        }

    def compute_object_dimensions_3d(
        self,
        detections: List[Dict[str, Any]],
        depth_data: List[Dict[str, Any]],
        keyframes: List[Any]
    ) -> List[Dict[str, Any]]:
        """
        Compute 3D dimensions and positions for each detection via depth backprojection.

        For each detection, backprojects bbox/mask pixels into 3D using the depth map
        and a pinhole camera model, then measures the 3D extent.

        Args:
            detections: List of detected objects with bounding boxes
            depth_data: Depth maps for each frame
            keyframes: Image keyframes

        Returns:
            Updated detections list with 'dimensions_3d' and 'position_3d' added
        """
        import cv2

        for det in detections:
            frame_idx = det.get('frame_idx', 0)
            if frame_idx >= len(depth_data) or frame_idx >= len(keyframes):
                frame_idx = 0

            depth_map = depth_data[frame_idx]['depth_map']
            keyframe = keyframes[frame_idx]
            image = keyframe.image
            img_h, img_w = image.shape[:2]
            depth_h, depth_w = depth_map.shape

            # Get focal length: EXIF if available, else 0.7 * width
            if keyframe.focal_length:
                fx = keyframe.focal_length * img_w / 36.0
            else:
                fx = img_w * 0.7
            fy = fx

            # Scale focal length for depth map resolution
            scale_x = depth_w / img_w
            scale_y = depth_h / img_h
            fx_d = fx * scale_x
            fy_d = fy * scale_y
            cx, cy = depth_w / 2.0, depth_h / 2.0

            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue

            x1, y1, x2, y2 = bbox

            mask = det.get('mask')
            if mask is not None and mask.size > 0:
                # Resize mask to depth map resolution
                mask_h, mask_w = mask.shape
                if mask_h != depth_h or mask_w != depth_w:
                    mask_resized = cv2.resize(
                        mask.astype(np.uint8),
                        (depth_w, depth_h),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                else:
                    mask_resized = mask.astype(bool)

                # Get pixel coordinates within the mask
                vs, us = np.where(mask_resized)
                if len(vs) < 5:
                    mask = None  # fall through to bbox path

            if mask is not None and mask.size > 0 and len(vs) >= 5:
                # Backproject mask pixels to 3D
                depths = depth_map[vs, us]
                valid = (depths > 0.1) & (depths < 10.0)
                if valid.sum() < 5:
                    continue

                us_v, vs_v, zs = us[valid].astype(float), vs[valid].astype(float), depths[valid]
                xs = (us_v - cx) * zs / fx_d
                ys = (vs_v - cy) * zs / fy_d

                # Use P2-P98 extent for robustness
                x_lo, x_hi = np.percentile(xs, 2), np.percentile(xs, 98)
                y_lo, y_hi = np.percentile(ys, 2), np.percentile(ys, 98)
                z_lo, z_hi = np.percentile(zs, 2), np.percentile(zs, 98)

                width_3d = float(x_hi - x_lo)
                height_3d = float(y_hi - y_lo)
                depth_3d = float(z_hi - z_lo)

                pos_x = float(np.median(xs))
                pos_y = float(np.median(ys))
                pos_z = float(np.median(zs))
            else:
                # Bbox fallback: backproject bbox corners using median depth at center
                bx1 = int(x1 * scale_x)
                by1 = int(y1 * scale_y)
                bx2 = int(x2 * scale_x)
                by2 = int(y2 * scale_y)
                bx1, bx2 = np.clip([bx1, bx2], 0, depth_w - 1)
                by1, by2 = np.clip([by1, by2], 0, depth_h - 1)

                if bx2 <= bx1 or by2 <= by1:
                    continue

                region = depth_map[by1:by2, bx1:bx2]
                if region.size == 0:
                    continue

                z_med = float(np.median(region))
                if z_med <= 0.1:
                    continue

                # Backproject bbox corners at median depth
                x3d_1 = (bx1 - cx) * z_med / fx_d
                x3d_2 = (bx2 - cx) * z_med / fx_d
                y3d_1 = (by1 - cy) * z_med / fy_d
                y3d_2 = (by2 - cy) * z_med / fy_d

                width_3d = float(abs(x3d_2 - x3d_1))
                height_3d = float(abs(y3d_2 - y3d_1))
                depth_3d = float(np.std(region[region > 0.1]) * 2) if np.any(region > 0.1) else 0.1

                pos_x = float((x3d_1 + x3d_2) / 2)
                pos_y = float((y3d_1 + y3d_2) / 2)
                pos_z = float(z_med)

            det['dimensions_3d'] = {
                'width': max(width_3d, 0.01),
                'height': max(height_3d, 0.01),
                'depth': max(depth_3d, 0.01)
            }
            det['position_3d'] = {
                'x': pos_x,
                'y': pos_y,
                'z': pos_z
            }

            logger.debug(
                f"  {det.get('class', '?')}: dims_3d=({width_3d:.2f}, {height_3d:.2f}, {depth_3d:.2f})m, "
                f"pos_3d=({pos_x:.2f}, {pos_y:.2f}, {pos_z:.2f})m"
            )

        return detections

    def apply_scale_to_depth(
        self,
        depth_data: List[Dict[str, Any]],
        scale_factor: float
    ) -> List[Dict[str, Any]]:
        """
        Apply scale factor to depth maps.

        Args:
            depth_data: List of depth data dictionaries
            scale_factor: Scale factor to apply

        Returns:
            Updated depth data with scaled depth maps
        """
        logger.info(f"Applying scale factor {scale_factor:.3f} to {len(depth_data)} depth maps")

        for depth_info in depth_data:
            depth_info['depth_map'] = depth_info['depth_map'] * scale_factor

            # Update stats
            depth_info['depth_stats'] = {
                'min_m': float(depth_info['depth_map'].min()),
                'max_m': float(depth_info['depth_map'].max()),
                'mean_m': float(depth_info['depth_map'].mean()),
                'median_m': float(np.median(depth_info['depth_map'])),
                'std_m': float(depth_info['depth_map'].std())
            }

        return depth_data
