# Changes: Per-Frame YOLO + Panorama-Space Dedup + Keyframe Fix

## Fix 11: Per-frame YOLO with panorama-space deduplication [HIGH]

Running YOLO on a letterboxed panorama (12000x1080 → 640x640) loses resolution and
misses small objects. Instead, run YOLO per-frame at full resolution for best recall,
then use the panorama only as a coordinate space for deduplication.

### `app/processing/object_detection.py`
- Added `deduplicate_via_panorama()` — computes ORB-based homographies from each
  downscaled frame to the panorama, projects per-frame bbox centers into panorama
  space, clusters same-class detections by proximity, keeps highest-confidence per cluster
- Added `_compute_homographies()` — ORB (2000 features) + BFMatcher + RANSAC homography
- Added `_project_point()` / `_project_bbox()` — perspective transform helpers
- `detect_objects_panoramic()` kept for reference but marked as legacy
- Updated module docstring to document detection strategy

### `debug_pipeline.py`
- Stage 3 now uses `deduplicate_via_panorama()` instead of `detect_objects_panoramic()`
- Per-frame YOLO always runs at full resolution; panorama used only for dedup
- Panorama visualization uses homography-projected bboxes

## Fix 12: Keyframe count per pass [MEDIUM]

### `debug_pipeline.py` (line 235)
- Changed from `max(6, target_keyframes // num_passes)` to `target_keyframes` per pass
- Each pass is a full 360-degree sweep and needs full angular coverage
- 6 keyframes per sweep = one every 60 degrees = too sparse for reliable detection

---

# Changes: Metric Depth Model + 3D Object Sizing + Focal Length Consistency

## Fix 1: Swap to Metric Depth Model [CRITICAL]

### `config/local.yaml` (line 16)
- Changed model from `depth-anything/Depth-Anything-V2-Base-hf` to `depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf`
- Same architecture, same HuggingFace API, same ~400MB — but outputs depth directly in meters

### `app/models/depth.py` (lines 78-105 → 78-84)
- Deleted the entire inversion+scaling block (inverse depth conversion, target_median scaling)
- Metric model outputs standard depth (higher = farther) directly in meters
- Only clip to 0.1-10.0m range

### `app/processing/reconstruction_3d.py` (line 128)
- Widened point cloud filter from 0.3-8.0m to 0.1-10.0m to match metric model range

## Fix 2: Object 3D Dimensions via Depth Backprojection [HIGH]

### `app/processing/depth_scale_estimator.py` (new method ~line 394)
- Added `compute_object_dimensions_3d(detections, depth_data, keyframes)` to `DepthScaleEstimator`
- For each detection, gets depth map from source frame
- Uses EXIF focal length when available, else `img_w * 0.7` fallback
- If mask available: backprojects mask pixels to 3D, computes P2-P98 extent in each axis
- If no mask: backprojects bbox corners using median depth at center
- Stores `det['dimensions_3d'] = {'width', 'height', 'depth'}` (meters)
- Stores `det['position_3d'] = {'x', 'y', 'z'}` (3D centroid, meters)

### `app/core/pipeline.py` (after line 99, new lines ~100-105)
- Calls `depth_scale_estimator.compute_object_dimensions_3d()` after stage 4 depth scale estimation
- Runs before 3D reconstruction, so detections have 3D data for all downstream stages

### `app/output/schema_generator.py` (lines 269-278)
- `generate_objects()` now prefers `dimensions_3d` from depth backprojection
- Falls back to pixel-to-room normalization only when `dimensions_3d` is absent

## Fix 3: Use 3D Positions in Spatial Analysis [MEDIUM]

### `app/processing/spatial_analysis.py` (lines 124-137)
- `calculate_object_positions()` now checks for `det.get('position_3d')` first
- Uses real depth-aware 3D coordinates when available
- Falls back to pixel-to-room normalization when not
- Fixes dedup: objects at different depths now get different 3D positions

## Fix 4: Fix Focal Length Inconsistency [MEDIUM]

### `app/processing/depth_scale_calibration.py` (line 172)
- Changed from `image.shape[1] * 1.2` to use keyframe's EXIF focal length if available, else `image.shape[1] * 0.7`
- Was producing ~1.7x wrong 3D projections for the calibration step
- Now consistent with `reconstruction_3d.py` and `depth_scale_estimator.py`

## Fix 5: Adjust Scale Estimator for Metric Model [MEDIUM]

### `app/processing/depth_scale_estimator.py` (line 285)
- Tightened sanity bounds from `0.1 < scale < 10.0` to `0.3 < scale < 3.0`
- Metric depth should produce scale near 1.0

### `app/processing/depth_scale_estimator.py` (in `_combine_estimates()`)
- Added confidence boost: if scale in 0.8-1.2, boost confidence by 15% (metric model confirmed accurate)

### `app/core/pipeline.py` (line ~107)
- Only apply scale correction if `abs(scale - 1.0) > 0.1` AND `confidence > 0.5`
- Prevents small noisy adjustments from degrading metric depth

## Fix 6: Relax Height Clamp [LOW]

### `app/processing/room_layout.py` (lines 303-312)
- With metric depth, the old 4m height clamp was too aggressive
- New logic: height > 6m → clamp to 3.0m; height < 1.5m → set to 2.7m; else trust measurement

## Fix 7: Update Metadata [COSMETIC]

### `app/output/schema_generator.py` (line 355)
- Changed `"Depth Anything V2"` to `"Depth Anything V2 Metric Indoor"` in models_used list

## Files Modified Summary

| File | Fix # | Change |
|------|-------|--------|
| `config/local.yaml` | 1 | Swap model ID to Metric Indoor |
| `app/models/depth.py` | 1 | Delete inversion+scaling, just clip 0.1-10m |
| `app/processing/reconstruction_3d.py` | 1 | Point cloud filter 0.1-10m |
| `app/processing/depth_scale_estimator.py` | 2, 5 | Add `compute_object_dimensions_3d()`, tighten scale bounds |
| `app/core/pipeline.py` | 2, 5 | Wire up 3D dims, adjust scale threshold |
| `app/output/schema_generator.py` | 2, 7 | Use `dimensions_3d`, update metadata |
| `app/processing/spatial_analysis.py` | 3 | Use `position_3d` for object positions |
| `app/processing/depth_scale_calibration.py` | 4 | Fix focal length from `1.2` to `0.7` |
| `app/processing/room_layout.py` | 6 | Relax height clamp to 6m |

---

# Round 2 Fixes: Multi-Frame Inflation + Ordering + Height Priors

Results from round 1 showed room area overshot to **365 sq ft** (6.95m × 4.88m × 4.61m).
Root causes: multi-frame point cloud inflation, wrong axis mapping, ordering bug, unreliable bbox height.

## Fix 8: Per-Frame Extents for Room Dimensions [CRITICAL]

### `app/processing/reconstruction_3d.py` (lines 80-163)
- `generate_point_cloud_from_depth()` now returns dict `{'points': ndarray, 'per_frame_extents': list}`
- Each frame computes P2/P98 extent in X, Y, Z before points are combined
- `reconstruct_3d()` updated to propagate `per_frame_extents` to reconstruction dict

### `app/core/pipeline.py` (lines 134-172)
- Fast mode handles new dict return from `generate_point_cloud_from_depth()`
- Extracts `per_frame_extents` from reconstruction and passes to `extract_room_layout()`

### `app/processing/room_layout.py` (lines 12-62, 279-335)
- `extract_room_layout()` accepts `per_frame_extents` parameter
- `estimate_room_dimensions()` accepts `per_frame_extents` parameter
- When ≥2 per-frame extents available: uses **median** of per-frame extents instead of combined cloud
- Camera coordinate mapping: Y=vertical→height, X/Z=horizontal→width/length (sorted by size)
- Falls back to combined cloud P2/P98 when per_frame_extents unavailable

**Why this fixes the inflation**: Combining 12 frames without camera pose alignment inflates the
point cloud bounds by ~2× in every axis. Per-frame extents measure each frame independently, then
the median gives a robust estimate of single-viewpoint room dimensions.

## Fix 9: Move compute_object_dimensions_3d After Scale Correction [HIGH]

### `app/core/pipeline.py` (lines 92-120)
- Moved `compute_object_dimensions_3d()` call to AFTER `apply_scale_to_depth()`
- Previously ran before scale correction, so 3D backprojection used uncorrected depth maps
- Now objects get correctly-scaled 3D dimensions

## Fix 10: Use Height Priors Even With 3D Dimensions [MEDIUM]

### `app/output/schema_generator.py` (lines 269-286)
- When `dimensions_3d` is available, still use `_OBJECT_HEIGHT_PRIORS` for height (Z dim)
- Bbox-based backprojected height includes background pixels and is unreliable without good
  segmentation masks (SAM2 was failing for all detections with 'reshaped_input_sizes' error)
- Falls back to backprojected height only for unknown object classes

---

## Updated Files Summary (Round 2)

| File | Fix # | Change |
|------|-------|--------|
| `app/processing/reconstruction_3d.py` | 8 | Return per-frame extents dict |
| `app/core/pipeline.py` | 8, 9 | Pass per_frame_extents, reorder 3D dims after scale |
| `app/processing/room_layout.py` | 8 | Use per-frame median extents for dimensions |
| `app/output/schema_generator.py` | 10 | Prefer height priors over backprojected height |

## Expected Outcome (Updated)

With per-frame extents and metric depth:
- **150 sq ft room** → expect 120-180 sq ft (was 365 sq ft in round 1)
- **Room height** → expect ~2.4-3.0m from Y-axis median (was 4.6m)
- **Object height** → known priors (chair 0.85m, table 0.75m) instead of inflated backprojection
- **Object width/depth** → from corrected depth maps (post-scale)
- **Scale factor** near 1.0 (metric model already calibrated)
