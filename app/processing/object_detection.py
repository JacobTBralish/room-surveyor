"""Object detection with adjacent-frame IoU-based deduplication.

Detection strategy:
  1. Run YOLO detection on each frame independently (no tracking).
  2. Merge same-class detections across adjacent frames by IoU (union-find).
     Adjacent dense frames are ~6deg apart, giving high overlap for the same object.
  3. Select highest-confidence keyframe-aligned detection per merge group.
  4. Cross-pass duplicates resolved downstream by 3D spatial dedup
     (spatial_analysis.deduplicate_by_position).

NOTE: BoT-SORT tracking was tested and found catastrophically broken for 360-degree
panning video — the tracker merges different physical objects (chair → table → TV)
as they pass through similar screen positions during camera rotation.
"""

from typing import Dict, List, Any, Optional
import numpy as np

from app.preprocessing.keyframe import KeyFrame
from app.models.model_manager import get_model_manager
from app.utils.logging import get_logger

logger = get_logger("processing.object_detection")

IGNORED_CLASSES = {'person', 'people', 'human'}


def detect_objects(
    keyframes: List[KeyFrame],
    use_segmentation: bool = True,
    all_frames: Optional[Dict[int, List[np.ndarray]]] = None,
) -> List[Dict[str, Any]]:
    """Detect and deduplicate objects using per-frame YOLO + IoU merge.

    Runs YOLO detection on each frame independently, then merges same-class
    detections across adjacent frames using IoU overlap (union-find). This
    correctly handles 360-degree panning video where 2D trackers fail.

    When all_frames is provided, detection runs on dense frames (~6deg apart)
    for thorough coverage and accurate IoU merging. Representatives are mapped
    to keyframe-aligned frames for downstream depth processing.

    Args:
        keyframes: List of keyframes with pass_id in metadata.
        use_segmentation: Whether to run SAM segmentation on representatives.
        all_frames: Optional dict mapping pass_id to all extracted frames (dense).

    Returns:
        List of deduplicated detection dicts, each with a unique 'id' field.
    """
    logger.info(f"Detecting objects in {len(keyframes)} keyframes")

    model_manager = get_model_manager()
    detector = model_manager.get_model("detector")

    segmentor = None
    if use_segmentation:
        try:
            segmentor = model_manager.get_model("segmentation")
            logger.info("SAM segmentation enabled")
        except Exception as e:
            logger.warning(f"Could not load segmentation model: {e}")

    # Group keyframes by pass_id
    pass_groups: Dict[int, List[tuple]] = {}
    for global_idx, kf in enumerate(keyframes):
        pid = (kf.metadata or {}).get('pass_id', 0)
        pass_groups.setdefault(pid, []).append((global_idx, kf))

    use_dense = all_frames is not None and len(all_frames) > 0

    # Compute pass offsets for frame_id -> dense_idx mapping
    pass_offset: Dict[int, int] = {}
    if use_dense:
        offset = 0
        for pid in sorted(all_frames):
            pass_offset[pid] = offset
            offset += len(all_frames[pid])

    all_detections: List[Dict[str, Any]] = []
    det_counter = 0

    for pass_id in sorted(pass_groups):
        indexed_kfs = pass_groups[pass_id]

        if use_dense and pass_id in all_frames:
            dense = all_frames[pass_id]

            # Build keyframe mapping
            poff = pass_offset.get(pass_id, 0)
            kf_dense_map: Dict[int, tuple] = {}
            for gidx, kf in indexed_kfs:
                didx = kf.frame_id - poff
                if 0 <= didx < len(dense):
                    kf_dense_map[didx] = (gidx, kf)
            kf_dense_indices = sorted(kf_dense_map.keys())

            # Run YOLO detection on each dense frame (no tracking)
            per_frame_dets: List[List[Dict[str, Any]]] = []
            for frame in dense:
                per_frame_dets.append(detector.detect(frame))

            total_raw = sum(len(fd) for fd in per_frame_dets)

            # Adjacent-frame same-class IoU merge
            representatives = _merge_adjacent_iou(
                per_frame_dets, kf_dense_map, kf_dense_indices
            )

            logger.info(
                f"Pass {pass_id}: {total_raw} raw detections across {len(dense)} dense frames "
                f"-> {len(representatives)} unique objects after IoU merge"
            )
        else:
            # Sparse: detect on keyframes only, merge adjacent pairs
            per_frame_dets = []
            for _, kf in indexed_kfs:
                per_frame_dets.append(detector.detect(kf.image))

            total_raw = sum(len(fd) for fd in per_frame_dets)

            # Build a trivial kf_dense_map where each frame IS a keyframe
            kf_dense_map = {}
            for seq_idx, (gidx, kf) in enumerate(indexed_kfs):
                kf_dense_map[seq_idx] = (gidx, kf)
            kf_dense_indices = sorted(kf_dense_map.keys())

            representatives = _merge_adjacent_iou(
                per_frame_dets, kf_dense_map, kf_dense_indices
            )

            logger.info(
                f"Pass {pass_id}: {total_raw} raw detections across {len(indexed_kfs)} keyframes "
                f"-> {len(representatives)} unique objects after IoU merge"
            )

        # Assign IDs and emit
        for det in representatives:
            det['id'] = f"det_{det_counter}"
            det['pass_id'] = pass_id
            det['merge_count'] = 1
            all_detections.append(det)
            det_counter += 1

    # Run segmentation on representative detections, grouped by source frame
    if segmentor is not None:
        dets_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        for det in all_detections:
            dets_by_frame.setdefault(det['frame_idx'], []).append(det)

        kf_by_idx = {i: kf for i, kf in enumerate(keyframes)}
        for frame_idx, frame_dets in dets_by_frame.items():
            kf = kf_by_idx.get(frame_idx)
            if kf is not None:
                _segment_detections(kf.image, frame_dets, segmentor)

    logger.info(f"Total: {len(all_detections)} unique objects across {len(pass_groups)} pass(es)")
    return all_detections


def _merge_adjacent_iou(
    per_frame_dets: List[List[Dict[str, Any]]],
    kf_dense_map: Dict[int, tuple],
    kf_dense_indices: List[int],
    iou_threshold: float = 0.3,
    max_gap: int = 2,
) -> List[Dict[str, Any]]:
    """Merge same-class detections across nearby frames by shift-compensated IoU.

    In a panning video, objects shift horizontally between frames. Raw IoU drops
    quickly because bboxes don't overlap after even small rotations. This function
    estimates the global horizontal shift between frame pairs (from same-class
    detection centers) and compensates before computing IoU.

    Compares frames within a window of `max_gap` to handle single-frame detection
    gaps where YOLO misses an object on one frame.

    Args:
        per_frame_dets: Per-frame detection lists (indexed 0..N-1).
        kf_dense_map: Maps frame index -> (global_kf_idx, keyframe).
        kf_dense_indices: Sorted list of frame indices that are keyframes.
        iou_threshold: Minimum shift-compensated IoU to merge.
        max_gap: Maximum frame gap for comparison (1=adjacent, 2=skip one, etc.).

    Returns:
        List of representative detections, each mapped to a keyframe.
    """
    # Flatten all detections with frame index
    all_dets: List[Dict[str, Any]] = []
    frame_starts: List[int] = []
    offset = 0
    for fi, frame_dets in enumerate(per_frame_dets):
        frame_starts.append(offset)
        for det in frame_dets:
            det['_frame'] = fi
            all_dets.append(det)
        offset += len(frame_dets)

    if not all_dets:
        return []

    n = len(all_dets)

    # Union-find with path compression
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    num_frames = len(per_frame_dets)

    # Compare same-class detections between frames within the gap window
    for fi in range(num_frames):
        for gap in range(1, max_gap + 1):
            fj = fi + gap
            if fj >= num_frames:
                break

            dets_i = per_frame_dets[fi]
            dets_j = per_frame_dets[fj]
            if not dets_i or not dets_j:
                continue

            # Estimate horizontal shift from same-class detection centers
            shift = _estimate_horizontal_shift(dets_i, dets_j)

            start_i = frame_starts[fi]
            start_j = frame_starts[fj]

            for i, det_i in enumerate(dets_i):
                if det_i['class'].lower() in IGNORED_CLASSES:
                    continue
                for j, det_j in enumerate(dets_j):
                    if det_j['class'].lower() in IGNORED_CLASSES:
                        continue
                    if det_i['class'] == det_j['class']:
                        # Shift-compensated IoU: move det_j's bbox back
                        shifted_bbox = [
                            det_j['bbox'][0] - shift,
                            det_j['bbox'][1],
                            det_j['bbox'][2] - shift,
                            det_j['bbox'][3],
                        ]
                        iou = _compute_iou(det_i['bbox'], shifted_bbox)
                        if iou > iou_threshold:
                            union(start_i + i, start_j + j)

    # Group by component — pick best keyframe detection (or best overall)
    groups: Dict[int, Dict[str, Any]] = {}

    for i, det in enumerate(all_dets):
        if det['class'].lower() in IGNORED_CLASSES:
            continue

        root = find(i)
        fi = det['_frame']
        is_kf = fi in kf_dense_map

        if is_kf:
            gidx, kf = kf_dense_map[fi]
            det['frame_idx'] = gidx
            det['image_size'] = (kf.image.shape[1], kf.image.shape[0])

        if root not in groups:
            groups[root] = {'kf_best': None, 'any_best': det}
        else:
            if det['confidence'] > groups[root]['any_best']['confidence']:
                groups[root]['any_best'] = det

        if is_kf:
            prev = groups[root]['kf_best']
            if prev is None or det['confidence'] > prev['confidence']:
                groups[root]['kf_best'] = det

    # Emit representatives
    result: List[Dict[str, Any]] = []
    for g in groups.values():
        rep = g['kf_best'] if g['kf_best'] is not None else g['any_best']

        if 'frame_idx' not in rep:
            nearest_di = min(kf_dense_indices, key=lambda x: abs(x - rep['_frame']))
            gidx, kf = kf_dense_map[nearest_di]
            rep['frame_idx'] = gidx
            rep['image_size'] = (kf.image.shape[1], kf.image.shape[0])

        rep.pop('_frame', None)
        result.append(rep)

    return result


def _estimate_horizontal_shift(
    dets_a: List[Dict[str, Any]],
    dets_b: List[Dict[str, Any]],
) -> float:
    """Estimate horizontal camera shift between two frames.

    Uses the median horizontal offset of same-class detection centers.
    In a panning video, all objects shift by roughly the same amount
    (slight parallax differences for near vs far objects).
    """
    offsets = []
    for da in dets_a:
        if da['class'].lower() in IGNORED_CLASSES:
            continue
        for db in dets_b:
            if db['class'].lower() in IGNORED_CLASSES:
                continue
            if da['class'] == db['class']:
                offset = db['bbox_center'][0] - da['bbox_center'][0]
                offsets.append(offset)
    if offsets:
        return float(np.median(offsets))
    return 0.0


def _compute_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    denom = area1 + area2 - inter

    return inter / denom if denom > 0 else 0.0


def _segment_detections(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    segmentor,
) -> List[Dict[str, Any]]:
    """Run SAM segmentation on detected objects."""
    if not detections:
        return detections

    boxes = [det['bbox'] for det in detections]

    try:
        seg_results = segmentor.segment_from_boxes(image, boxes)
        for det, seg in zip(detections, seg_results):
            det['mask'] = seg.get('mask')
            det['mask_area'] = seg.get('area', 0)
            det['mask_bbox'] = seg.get('bbox')
            det['mask_centroid'] = seg.get('centroid')
            det['seg_score'] = seg.get('score', 0.5)
    except Exception as e:
        logger.warning(f"Segmentation failed, using bounding boxes: {e}")
        for det in detections:
            det['mask'] = None
            det['mask_area'] = _bbox_area(det['bbox'])
            det['mask_centroid'] = _bbox_center(det['bbox'])
            det['seg_score'] = 0.0

    return detections


def _bbox_area(bbox: List[float]) -> float:
    """Calculate area of bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return max(0, (x2 - x1) * (y2 - y1))


def _bbox_center(bbox: List[float]) -> tuple:
    """Calculate center of bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)
