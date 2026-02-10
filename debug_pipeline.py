#!/usr/bin/env python3
"""
Debug pipeline — run the real RoomSurveyor pipeline locally and save
visualizations at every stage.

Usage:
    python debug_pipeline.py ./room_video.mp4 -o debug_output/
    python debug_pipeline.py ./test_images/ -o debug_output/
    python debug_pipeline.py ./room_video.mp4 -o debug_output/ --ref length=3.8
    python debug_pipeline.py ./level.mp4 --input2 ./tilted.mp4 -o debug_output/
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts():
    return time.perf_counter()


def _elapsed(start):
    return time.perf_counter() - start


def _save_text(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


def _m_to_ft(m: float) -> float:
    return m * 3.28084


def _make_grid(images: List[np.ndarray], cols: int = 4, cell_size: int = 400) -> np.ndarray:
    """Tile images into a grid, resizing each to cell_size."""
    rows = math.ceil(len(images) / cols)
    grid = np.zeros((rows * cell_size, cols * cell_size, 3), dtype=np.uint8)
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        thumb = cv2.resize(img, (cell_size, cell_size))
        grid[r * cell_size:(r + 1) * cell_size, c * cell_size:(c + 1) * cell_size] = thumb
    return grid

# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def load_input(input_path: str, max_frames: int, frame_interval: float):
    """Return a list of BGR numpy arrays from a video file or image directory."""
    p = Path(input_path)
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
        if not files:
            sys.exit(f"No images found in {p}")
        frames = []
        for f in files[:max_frames]:
            img = cv2.imread(str(f))
            if img is not None:
                frames.append(img)
        print(f"  Loaded {len(frames)} images from directory")
        return frames
    elif p.is_file():
        video_bytes = p.read_bytes()
        try:
            from app.preprocessing.video import extract_frames_decord
            frames = extract_frames_decord(video_bytes, frame_interval, max_frames)
            # decord returns RGB; convert to BGR for OpenCV
            frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) if f.shape[2] == 3 else f for f in frames]
            print(f"  Extracted {len(frames)} frames from video (decord)")
            return frames
        except Exception as e:
            print(f"  decord failed ({e}), falling back to OpenCV VideoCapture")
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            step = max(1, int(fps * frame_interval))
            frames = []
            idx = 0
            while cap.isOpened() and len(frames) < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % step == 0:
                    frames.append(frame)
                idx += 1
            cap.release()
            print(f"  Extracted {len(frames)} frames from video (OpenCV)")
            return frames
    else:
        sys.exit(f"Input path does not exist: {p}")

# ---------------------------------------------------------------------------
# Main debug pipeline
# ---------------------------------------------------------------------------

def run_debug_pipeline(
    input_path: str,
    output_dir: str,
    mode: str = "standard",
    max_frames: int = 120,
    target_keyframes: int = 12,
    frame_interval: float = 0.0,
    references: Optional[Dict[str, float]] = None,
    skip_segmentation: bool = False,
    input2_path: Optional[str] = None,
):
    from app.utils.logging import setup_logging
    setup_logging("INFO")

    from app.config import get_settings
    from app.preprocessing.quality import assess_image_quality
    from app.preprocessing.keyframe import KeyFrame, select_keyframes
    from app.processing.depth_estimation import estimate_depth_maps
    from app.processing.object_detection import detect_objects
    from app.processing.depth_scale_estimator import DepthScaleEstimator
    from app.processing.reconstruction_3d import generate_point_cloud_from_depth
    from app.processing.room_layout import extract_room_layout
    from app.processing.depth_scale_calibration import DepthScaleCalibrator
    from app.processing.spatial_analysis import analyze_spatial_relationships
    from app.output.schema_generator import generate_output_schema
    from app.utils.visualization import (
        build_class_color_map, draw_detections, draw_masks_overlay,
        draw_objects_3d_with_legend,
        colorize_depth, depth_overlay, add_text_block,
    )

    settings = get_settings()
    mode_config = settings.processing.modes[mode]

    out = Path(output_dir)
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)

    stage_times: Dict[str, float] = {}
    summary_lines: List[str] = []

    def log(msg: str):
        print(msg)
        summary_lines.append(msg)

    pipeline_start = _ts()

    num_passes = 2 if input2_path else 1

    log("=" * 60)
    log("RoomSurveyor Debug Pipeline")
    log("=" * 60)
    log(f"Input : {input_path}")
    if input2_path:
        log(f"Input2: {input2_path}")
    log(f"Output: {output_dir}")
    log(f"Mode  : {mode}")
    log(f"Passes: {num_passes}")
    log("")

    # -----------------------------------------------------------------------
    # Stage 1 — Load input + keyframes
    # -----------------------------------------------------------------------
    log("--- Stage 1: Load Input & Keyframe Selection ---")
    t0 = _ts()

    def _auto_interval(path_str, max_fr, default_interval):
        """Probe video duration and compute interval to cover full video.
        Returns (interval, duration, fps) tuple."""
        p = Path(path_str)
        if p.is_file() and p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.webm'}:
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_video_frames / fps if fps > 0 else 0
            cap.release()
            if duration > 0:
                interval = max(0.5, duration / max_fr)
                return interval, duration, fps
        return default_interval, 0, 30

    # Load frames from each pass
    pass_frames: List[List[np.ndarray]] = []
    input_paths = [input_path] + ([input2_path] if input2_path else [])

    for pass_idx, inp in enumerate(input_paths):
        fi = frame_interval
        if fi <= 0:
            fi, dur, fps = _auto_interval(inp, max_frames, settings.processing.video.frame_interval)
            log(f"  Pass {pass_idx}: {dur:.1f}s, {fps:.0f}fps -> auto interval {fi:.2f}s "
                f"({max_frames} max frames covers full duration)")
        else:
            dur = 0
        frames = load_input(inp, max_frames, fi)
        pass_frames.append(frames)
        log(f"  Pass {pass_idx}: {len(frames)} frames from {inp}")

    # Build KeyFrame objects with quality assessment, tagged by pass_id
    all_keyframes: List[KeyFrame] = []
    quality_rows: List[str] = ["frame_id  pass  quality  blur     brightness  contrast  selected"]
    global_frame_id = 0

    for pass_idx, frames in enumerate(pass_frames):
        for frame in frames:
            qi = assess_image_quality(frame)
            kf = KeyFrame(
                image=frame,
                frame_id=global_frame_id,
                quality_score=qi["quality_score"],
                metadata={
                    "blur_score": qi["blur_score"],
                    "brightness": qi["brightness"],
                    "contrast": qi["contrast"],
                    "pass_id": pass_idx,
                },
            )
            all_keyframes.append(kf)
            global_frame_id += 1

    # Select keyframes per pass — uniform temporal spacing within each pass
    min_blur_quality = 20.0
    selected: List[KeyFrame] = []

    for pass_idx in range(num_passes):
        pass_kfs = [kf for kf in all_keyframes if (kf.metadata or {}).get('pass_id') == pass_idx]
        usable = [kf for kf in pass_kfs if kf.quality_score >= min_blur_quality]
        if not usable:
            usable = pass_kfs

        # Each pass is a full 360-degree sweep — give it full keyframe count
        pass_target = target_keyframes

        if len(usable) <= pass_target:
            pass_selected = usable
        else:
            step = len(usable) / pass_target
            pass_selected = [usable[int(i * step)] for i in range(pass_target)]
        selected.extend(pass_selected)
        log(f"  Pass {pass_idx}: {len(usable)} usable / {len(pass_kfs)} total, "
            f"picked {len(pass_selected)} evenly spaced")

    selected_ids = {kf.frame_id for kf in selected}

    for kf in all_keyframes:
        sel = "YES" if kf.frame_id in selected_ids else "no"
        m = kf.metadata or {}
        quality_rows.append(
            f"{kf.frame_id:<10}{m.get('pass_id', 0):<6}{kf.quality_score:>7.1f}  {m.get('blur_score', 0):>7.1f}  "
            f"{m.get('brightness', 0):>10.1f}  {m.get('contrast', 0):>8.1f}  {sel}"
        )

    total_frames = sum(len(pf) for pf in pass_frames)
    stage_times["01_keyframes"] = _elapsed(t0)
    log(f"  {total_frames} total frames -> {len(selected)} keyframes  ({stage_times['01_keyframes']:.2f}s)")

    # Save keyframe visualizations
    d1 = out / "01_keyframes"
    d1.mkdir()

    for kf in selected:
        q_label = f"q{kf.quality_score:.1f}"
        img_out = add_text_block(kf.image, [f"Frame {kf.frame_id}  Quality: {kf.quality_score:.1f}"])
        cv2.imwrite(str(d1 / f"frame_{kf.frame_id:02d}_{q_label}.jpg"), img_out)

    # Keyframe grid — selected in color, rejected dimmed
    grid_imgs = []
    pass_colors = [(0, 255, 0), (0, 200, 255)]  # green for pass 0, yellow for pass 1
    for kf in all_keyframes:
        thumb = kf.image.copy()
        if kf.frame_id not in selected_ids:
            thumb = (thumb * 0.35).astype(np.uint8)
        pid = (kf.metadata or {}).get('pass_id', 0)
        label = f"P{pid}#{kf.frame_id} q={kf.quality_score:.0f}"
        color = pass_colors[pid % len(pass_colors)]
        cv2.putText(thumb, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        grid_imgs.append(thumb)
    if grid_imgs:
        cv2.imwrite(str(d1 / "keyframe_grid.jpg"), _make_grid(grid_imgs))

    _save_text(d1 / "keyframe_stats.txt", "\n".join(quality_rows))

    keyframes = selected  # work with selected from here on

    # -----------------------------------------------------------------------
    # Stage 1b — Coverage Visualization & Panorama Stitch Test
    # -----------------------------------------------------------------------
    log("\n--- Stage 1b: Coverage & Stitch Test ---")
    t0 = _ts()
    d1b = out / "01b_stitch_test"
    d1b.mkdir()

    # These will be used by Stage 3 for panorama-space dedup
    pano_by_pass: Dict[int, Any] = {}   # pass_id → panorama image
    pano_ok = False

    sorted_kfs = sorted(keyframes, key=lambda kf: kf.frame_id)

    # Build coverage strip per pass, then stack vertically
    strip_h = 300
    pass_strips = {}
    for kf in sorted_kfs:
        pid = (kf.metadata or {}).get('pass_id', 0)
        h_img, w_img = kf.image.shape[:2]
        crop_w = int(w_img * 0.4)
        x_start = (w_img - crop_w) // 2
        crop = kf.image[:, x_start:x_start + crop_w]
        crop_resized = cv2.resize(crop, (int(crop_w * strip_h / h_img), strip_h))
        color = pass_colors[pid % len(pass_colors)]
        cv2.putText(crop_resized, f"P{pid}#{kf.frame_id}", (4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        pass_strips.setdefault(pid, []).append(crop_resized)

    coverage_rows = []
    for pid in sorted(pass_strips):
        row = np.hstack(pass_strips[pid])
        coverage_rows.append(row)
        log(f"  Coverage strip pass {pid}: {len(pass_strips[pid])} frames, {row.shape[1]}x{row.shape[0]}px")

    if coverage_rows:
        # Pad rows to same width for vstack
        max_w = max(r.shape[1] for r in coverage_rows)
        padded = []
        for row in coverage_rows:
            if row.shape[1] < max_w:
                pad = np.zeros((row.shape[0], max_w - row.shape[1], 3), dtype=np.uint8)
                row = np.hstack([row, pad])
            padded.append(row)
        coverage_strip = np.vstack(padded)
        cv2.imwrite(str(d1b / "coverage_strip.jpg"), coverage_strip)

    # Attempt panorama stitch per pass (faster, avoids cross-angle failures)
    stitch_size = 640  # max dimension for stitching
    def _downscale(img, max_dim):
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return img
        scale = max_dim / max(h, w)
        return cv2.resize(img, (int(w * scale), int(h * scale)))

    status_names = {
        cv2.Stitcher_OK: "OK",
        cv2.Stitcher_ERR_NEED_MORE_IMGS: "NEED_MORE_IMAGES",
        cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "HOMOGRAPHY_FAIL",
        cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "CAMERA_PARAMS_FAIL",
    }

    # Group keyframes by pass for independent stitching
    pass_kf_groups: Dict[int, List[Any]] = {}
    for kf in sorted_kfs:
        pid = (kf.metadata or {}).get('pass_id', 0)
        pass_kf_groups.setdefault(pid, []).append(kf)

    for pid in sorted(pass_kf_groups):
        pass_kfs = pass_kf_groups[pid]
        log(f"  Stitching pass {pid}: {len(pass_kfs)} keyframes (downscaled to {stitch_size}px)...")
        small_imgs = [_downscale(kf.image, stitch_size) for kf in pass_kfs]
        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
        status, pano = stitcher.stitch(small_imgs)
        status_str = status_names.get(status, f"UNKNOWN({status})")
        log(f"    Pass {pid} stitch: {status_str}")
        if status == cv2.Stitcher_OK:
            ph, pw = pano.shape[:2]
            log(f"    Panorama size: {pw}x{ph}")
            pano_by_pass[pid] = pano
            cv2.imwrite(str(d1b / f"panorama_pass{pid}.jpg"), pano)
        else:
            log(f"    Pass {pid} stitch failed")

    pano_ok = len(pano_by_pass) > 0
    if pano_ok:
        log(f"  Stitched {len(pano_by_pass)}/{len(pass_kf_groups)} passes successfully")
    else:
        log(f"  All stitches failed — see coverage_strip.jpg for frame-by-frame view")

    # Pairwise overlap analysis
    log("\n  Pairwise overlap (ORB features):")
    overlap_lines = ["frame_a  frame_b  matches  status"]
    orb = cv2.ORB_create(nfeatures=1000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    total_pairs = 0
    good_pairs = 0
    for i in range(len(sorted_kfs) - 1):
        img_a = cv2.cvtColor(sorted_kfs[i].image, cv2.COLOR_BGR2GRAY)
        img_b = cv2.cvtColor(sorted_kfs[i + 1].image, cv2.COLOR_BGR2GRAY)
        kp_a, des_a = orb.detectAndCompute(img_a, None)
        kp_b, des_b = orb.detectAndCompute(img_b, None)
        if des_a is not None and des_b is not None:
            matches = bf.match(des_a, des_b)
            n_matches = len(matches)
        else:
            n_matches = 0
        total_pairs += 1
        pair_ok = "GOOD" if n_matches >= 30 else "WEAK" if n_matches >= 10 else "POOR"
        if n_matches >= 30:
            good_pairs += 1
        overlap_lines.append(
            f"{sorted_kfs[i].frame_id:<9}{sorted_kfs[i+1].frame_id:<9}"
            f"{n_matches:>7}  {pair_ok}"
        )
        log(f"    Frame {sorted_kfs[i].frame_id} <-> {sorted_kfs[i+1].frame_id}: "
            f"{n_matches} matches ({pair_ok})")

    if total_pairs > 0:
        coverage_pct = good_pairs / total_pairs * 100
        log(f"\n  Overlap summary: {good_pairs}/{total_pairs} pairs have good overlap ({coverage_pct:.0f}%)")
    overlap_lines.append(f"\nGood pairs: {good_pairs}/{total_pairs}")
    _save_text(d1b / "overlap_analysis.txt", "\n".join(overlap_lines))

    stage_times["01b_stitch"] = _elapsed(t0)
    log(f"  ({stage_times['01b_stitch']:.2f}s)")

    # -----------------------------------------------------------------------
    # Stage 2 — Depth Estimation
    # -----------------------------------------------------------------------
    log("\n--- Stage 2: Depth Estimation ---")
    t0 = _ts()
    depth_data = estimate_depth_maps(keyframes)
    stage_times["02_depth"] = _elapsed(t0)
    log(f"  {len(depth_data)} depth maps  ({stage_times['02_depth']:.2f}s)")

    d2 = out / "02_depth"
    d2.mkdir()

    depth_stats_lines = ["frame_id  min_m    max_m    mean_m   median_m"]
    for kf, dd in zip(keyframes, depth_data):
        s = dd["depth_stats"]
        depth_stats_lines.append(
            f"{dd['frame_id']:<10}{s['min_m']:>8.2f}{s['max_m']:>8.2f}"
            f"{s['mean_m']:>8.2f}{s['median_m']:>8.2f}"
        )
        dc = colorize_depth(dd["depth_map"])
        cv2.imwrite(str(d2 / f"frame_{dd['frame_id']:02d}_depth.jpg"), dc)
        ov = depth_overlay(kf.image, dc, alpha=0.5)
        cv2.imwrite(str(d2 / f"frame_{dd['frame_id']:02d}_depth_overlay.jpg"), ov)

    _save_text(d2 / "depth_stats.txt", "\n".join(depth_stats_lines))

    # -----------------------------------------------------------------------
    # Stage 3 — Object Detection (YOLO tracking-based dedup)
    # -----------------------------------------------------------------------
    log("\n--- Stage 3: Object Detection ---")
    t0 = _ts()

    # Build all_frames dict for dense tracking — YOLO tracking runs on all
    # extracted frames (~6deg apart) for accurate ID assignment, but only
    # emits detections from keyframe-aligned frames.
    all_frames_dict = {i: frames for i, frames in enumerate(pass_frames)}

    merged_detections = detect_objects(
        keyframes,
        use_segmentation=not skip_segmentation,
        all_frames=all_frames_dict,
    )
    stage_times["03_detections"] = _elapsed(t0)
    log(f"  IoU merge: {len(merged_detections)} unique objects  "
        f"({stage_times['03_detections']:.2f}s)")

    d3 = out / "03_detections"
    d3.mkdir()

    # Visualize detections grouped by source frame
    if merged_detections and keyframes:
        cmap = build_class_color_map(merged_detections)
        kf_by_idx = {i: kf for i, kf in enumerate(keyframes)}

        merged_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        for det in merged_detections:
            fidx = det.get("frame_idx", 0)
            merged_by_frame.setdefault(fidx, []).append(det)

        for fidx in sorted(merged_by_frame):
            kf = kf_by_idx.get(fidx)
            if kf is None:
                continue
            frame_dets = merged_by_frame[fidx]
            vis = draw_detections(kf.image, frame_dets, cmap, show_id=True)
            cv2.imwrite(str(d3 / f"frame_{fidx:02d}_detections.jpg"), vis)

        # Overview: frame with the most detections, with legend of all
        best_fidx = max(merged_by_frame, key=lambda k: len(merged_by_frame[k]))
        best_kf = kf_by_idx.get(best_fidx, keyframes[0])
        vis = draw_objects_3d_with_legend(
            best_kf.image, merged_by_frame[best_fidx], cmap, legend_detections=merged_detections
        )
        cv2.imwrite(str(d3 / "merged_detections.jpg"), vis)

    merge_lines = ["det_id            class              confidence  frame"]
    for det in merged_detections:
        merge_lines.append(
            f"{det.get('id', '?'):<18}{det['class']:<19}{det['confidence']:>10.3f}  "
            f"{det.get('frame_idx', '?')}"
        )
    _save_text(d3 / "merge_summary.txt", "\n".join(merge_lines))

    # -----------------------------------------------------------------------
    # Stage 4 — Segmentation visualization (if masks exist)
    # -----------------------------------------------------------------------
    has_masks = any(det.get("mask") is not None for det in merged_detections)
    if has_masks:
        log("\n--- Stage 4: Segmentation ---")
        d4 = out / "04_segmentation"
        d4.mkdir()

        seg_stats_lines = ["det_id            class              mask_area  seg_score"]
        for det in merged_detections:
            seg_stats_lines.append(
                f"{det.get('id', '?'):<18}{det['class']:<19}"
                f"{det.get('mask_area', 0):>10}  {det.get('seg_score', 0):.3f}"
            )
        _save_text(d4 / "segmentation_stats.txt", "\n".join(seg_stats_lines))

        # Overlay masks per frame (using representative detections)
        dets_by_frame_seg: Dict[int, List[Dict[str, Any]]] = {}
        for det in merged_detections:
            dets_by_frame_seg.setdefault(det.get('frame_idx', 0), []).append(det)
        for i, kf in enumerate(keyframes):
            frame_dets = dets_by_frame_seg.get(i, [])
            if frame_dets and any(d.get("mask") is not None for d in frame_dets):
                cmap = build_class_color_map(frame_dets)
                vis = draw_masks_overlay(kf.image, frame_dets, cmap)
            else:
                vis = kf.image.copy()
            cv2.imwrite(str(d4 / f"frame_{kf.frame_id:02d}_segmentation.jpg"), vis)
    else:
        log("\n--- Stage 4: Segmentation (skipped — no masks) ---")

    detections = merged_detections

    # -----------------------------------------------------------------------
    # Stage 5 — Depth Scale Refinement + 3D dimensions
    # -----------------------------------------------------------------------
    log("\n--- Stage 5: Depth Scale Refinement ---")
    t0 = _ts()

    estimator = DepthScaleEstimator()
    scale_result = estimator.estimate_scale(detections, depth_data, keyframes)

    scale_factor = scale_result["scale_factor"]
    scale_conf = scale_result["confidence"]
    if abs(scale_factor - 1.0) > 0.1 and scale_conf > 0.5:
        log(f"  Applying scale {scale_factor:.3f} (conf {scale_conf:.2f})")
        depth_data = estimator.apply_scale_to_depth(depth_data, scale_factor)
    else:
        log(f"  Scale ~1.0 or low confidence — no adjustment (scale={scale_factor:.3f}, conf={scale_conf:.2f})")

    detections = estimator.compute_object_dimensions_3d(detections, depth_data, keyframes)
    stage_times["05_scale"] = _elapsed(t0)
    log(f"  ({stage_times['05_scale']:.2f}s)")

    # -----------------------------------------------------------------------
    # Stage 6 — Point Cloud + Room Layout
    # -----------------------------------------------------------------------
    log("\n--- Stage 6: Point Cloud & Room Layout ---")
    t0 = _ts()
    depth_result = generate_point_cloud_from_depth(keyframes, depth_data)
    per_frame_extents = depth_result["per_frame_extents"]
    point_cloud = depth_result["points"]

    layout = extract_room_layout(point_cloud, per_frame_extents=per_frame_extents)
    stage_times["06_layout"] = _elapsed(t0)

    dims = layout["dimensions"]
    log(f"  Room: {dims['width']:.2f} x {dims['length']:.2f} x {dims['height']:.2f} m")
    log(f"        {_m_to_ft(dims['width']):.1f} x {_m_to_ft(dims['length']):.1f} x {_m_to_ft(dims['height']):.1f} ft")
    log(f"  ({stage_times['06_layout']:.2f}s)")

    # -----------------------------------------------------------------------
    # Stage 7 — Reference / Calibration
    # -----------------------------------------------------------------------
    log("\n--- Stage 7: Scale Calibration ---")
    t0 = _ts()

    if references:
        horiz_scales = []
        ref_labels = []
        for dim, val in references.items():
            est = dims.get(dim, 0)
            ref_labels.append(f"{dim}={val}m")
            if dim == "height":
                dims["height"] = val
            elif est > 0:
                horiz_scales.append(val / est)
        if horiz_scales:
            avg_s = sum(horiz_scales) / len(horiz_scales)
            dims["width"] *= avg_s
            dims["length"] *= avg_s
        calibration = {
            "scale_factor": 1.0,
            "method": "reference_measurement",
            "confidence": 0.95,
            "reference_object": ", ".join(ref_labels),
        }
        log(f"  Applied reference: {', '.join(ref_labels)}")
    else:
        if scale_result.get("confidence", 0) >= 0.6:
            calibration = {
                "scale_factor": 1.0,
                "method": f"object_priors ({scale_result.get('num_objects', 0)} objects)",
                "confidence": scale_result["confidence"],
                "reference_object": "detected_objects",
            }
        else:
            calibrator = DepthScaleCalibrator()
            calibration = calibrator.calibrate(detections, depth_data, keyframes, layout)
            scale = calibration.get("scale_factor", 1.0)
            if scale != 1.0:
                for k in ("width", "length", "height"):
                    dims[k] *= scale
        log(f"  Method: {calibration.get('method', '?')}  confidence: {calibration.get('confidence', 0):.2f}")

    stage_times["07_calibration"] = _elapsed(t0)

    # Reprint post-calibration dims
    log(f"  Final dims: {dims['width']:.2f} x {dims['length']:.2f} x {dims['height']:.2f} m")

    # -----------------------------------------------------------------------
    # Stage 8 — Spatial Analysis
    # -----------------------------------------------------------------------
    log("\n--- Stage 8: Spatial Analysis ---")
    t0 = _ts()
    spatial = analyze_spatial_relationships(detections, layout)
    deduped = spatial.get("detections", detections)
    stage_times["08_spatial"] = _elapsed(t0)

    before_count = len(detections)
    after_count = len(deduped)
    log(f"  Dedup: {before_count} -> {after_count} objects  ({stage_times['08_spatial']:.2f}s)")

    # -----------------------------------------------------------------------
    # Stage 9 — Output Schema
    # -----------------------------------------------------------------------
    log("\n--- Stage 9: Generate Output ---")
    t0 = _ts()
    total_time = _elapsed(pipeline_start)

    result = generate_output_schema(
        job_id="debug-run",
        mode=mode,
        layout=layout,
        detections=deduped,
        spatial_analysis=spatial,
        calibration=calibration,
        processing_time=total_time,
        num_frames=len(keyframes),
    )
    stage_times["09_output"] = _elapsed(t0)

    # -----------------------------------------------------------------------
    # Save 05_3d_analysis artifacts
    # -----------------------------------------------------------------------
    d5 = out / "05_3d_analysis"
    d5.mkdir()

    # Detections annotated with 3D position + dimensions
    # Group detections by source frame so bboxes are drawn on the correct image
    if deduped and keyframes:
        cmap = build_class_color_map(deduped)

        # Build frame_idx -> keyframe lookup
        kf_by_idx = {i: kf for i, kf in enumerate(keyframes)}

        # Group detections by source frame
        dets_by_frame: Dict[int, List[Dict[str, Any]]] = {}
        for det in deduped:
            fidx = det.get("frame_idx", 0)
            dets_by_frame.setdefault(fidx, []).append(det)

        # Draw each frame's detections on that frame, save per-frame images
        for fidx in sorted(dets_by_frame.keys()):
            kf = kf_by_idx.get(fidx)
            if kf is None:
                continue
            frame_dets = dets_by_frame[fidx]
            vis = draw_objects_3d_with_legend(kf.image, frame_dets, cmap, legend_detections=frame_dets)
            cv2.imwrite(str(d5 / f"objects_3d_frame_{fidx:02d}.jpg"), vis)

        # Main overview: best frame's boxes drawn, full legend of all objects
        best_fidx = max(dets_by_frame, key=lambda k: len(dets_by_frame[k]))
        best_kf = kf_by_idx.get(best_fidx, keyframes[0])
        best_dets = dets_by_frame[best_fidx]
        vis = draw_objects_3d_with_legend(best_kf.image, best_dets, cmap, legend_detections=deduped)
        cv2.imwrite(str(d5 / "objects_3d.jpg"), vis)

    room_lines = [
        "Room Layout",
        f"  Width : {dims['width']:.2f} m  ({_m_to_ft(dims['width']):.1f} ft)",
        f"  Length: {dims['length']:.2f} m  ({_m_to_ft(dims['length']):.1f} ft)",
        f"  Height: {dims['height']:.2f} m  ({_m_to_ft(dims['height']):.1f} ft)",
        f"  Area  : {dims['width'] * dims['length']:.1f} m2",
        f"  Walls : {len(layout.get('walls', []))}",
    ]
    _save_text(d5 / "room_layout.txt", "\n".join(room_lines))

    dedup_lines = [
        f"Before: {before_count}",
        f"After : {after_count}",
        f"Removed: {before_count - after_count}",
        "",
        "Kept objects:",
    ]
    for det in deduped:
        dedup_lines.append(f"  {det.get('id', '?')}  {det['class']}  conf={det['confidence']:.2f}")
    _save_text(d5 / "deduplication.txt", "\n".join(dedup_lines))

    rel_lines = [f"Spatial relationships: {len(spatial.get('relationships', []))}"]
    for rel in spatial.get("relationships", []):
        rel_lines.append(
            f"  {rel['object_id']} {rel['relationship']} {rel['related_object_id']} "
            f"(dist={rel.get('distance', '?')})"
        )
    _save_text(d5 / "relationships.txt", "\n".join(rel_lines))

    # -----------------------------------------------------------------------
    # Save 06_output
    # -----------------------------------------------------------------------
    d6 = out / "06_output"
    d6.mkdir()

    result_dict = result.model_dump()
    with open(d6 / "result.json", "w") as f:
        json.dump(result_dict, f, indent=2, default=str)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    total_time = _elapsed(pipeline_start)
    log(f"\n{'=' * 60}")
    log("PIPELINE COMPLETE")
    log(f"{'=' * 60}")
    log(f"Total time: {total_time:.2f}s")
    log("")
    log("Stage timings:")
    for stage, t in stage_times.items():
        log(f"  {stage:<20} {t:>6.2f}s")
    log("")
    log(f"Passes: {num_passes}")
    log(f"Room: {dims['width']:.2f} x {dims['length']:.2f} x {dims['height']:.2f} m")
    log(f"Objects: {after_count}")
    log(f"Output: {out.resolve()}")

    _save_text(out / "summary.txt", "\n".join(summary_lines))
    print(f"\nAll outputs saved to {out.resolve()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_ref(ref_str: str) -> Dict[str, float]:
    """Parse 'dim=value' pairs like 'length=3.8,width=4.2'."""
    refs = {}
    for part in ref_str.split(","):
        if "=" not in part:
            continue
        dim, val = part.strip().split("=", 1)
        refs[dim.strip()] = float(val.strip())
    return refs


def main():
    parser = argparse.ArgumentParser(
        description="Run RoomSurveyor pipeline with stage-by-stage debug visualizations",
    )
    parser.add_argument("input", help="Video file (.mp4) or directory of images")
    parser.add_argument("--input2", default=None,
                        help="Second video for two-pass capture (e.g. tilted-down video)")
    parser.add_argument("-o", "--output", default="debug_output", help="Output directory (default: debug_output)")
    parser.add_argument("--mode", default="standard", choices=["fast", "standard", "high_accuracy"])
    parser.add_argument("--max-frames", type=int, default=120, help="Max frames to extract per video (default: 120)")
    parser.add_argument("--target-keyframes", type=int, default=12)
    parser.add_argument("--frame-interval", type=float, default=0.0,
                        help="Seconds between extracted frames (default: auto-compute to cover full video)")
    parser.add_argument("--ref", default=None, help="Reference measurement, e.g. 'length=3.8' or 'width=4.2,height=2.7'")
    parser.add_argument("--lwh", nargs=3, type=float, metavar=("L", "W", "H"),
                        help="Room dimensions in meters: length width height (shorthand for --ref)")
    parser.add_argument("--skip-segmentation", action="store_true", help="Skip SAM segmentation")

    args = parser.parse_args()
    references = parse_ref(args.ref) if args.ref else None
    if args.lwh:
        references = references or {}
        references["length"] = args.lwh[0]
        references["width"] = args.lwh[1]
        references["height"] = args.lwh[2]

    run_debug_pipeline(
        input_path=args.input,
        output_dir=args.output,
        mode=args.mode,
        max_frames=args.max_frames,
        target_keyframes=args.target_keyframes,
        frame_interval=args.frame_interval,
        references=references,
        skip_segmentation=args.skip_segmentation,
        input2_path=args.input2,
    )


if __name__ == "__main__":
    main()
