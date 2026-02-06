#!/usr/bin/env python3
"""Visualize analysis results with detections and depth maps"""

import sys
import json
import cv2
import numpy as np
from pathlib import Path
import base64
import argparse

def decode_image(image_data: dict) -> np.ndarray:
    """Decode base64 image to numpy array"""
    img_bytes = base64.b64decode(image_data['data'])
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img

def draw_detections(image: np.ndarray, detections: list) -> np.ndarray:
    """Draw detection boxes on image"""
    img = image.copy()

    for det in detections:
        bbox = det['boundingBox']
        x1, y1 = int(bbox['x']), int(bbox['y'])
        x2, y2 = int(bbox['x'] + bbox['width']), int(bbox['y'] + bbox['height'])

        # Draw box
        color = (0, 255, 0)  # Green
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{det['type']} {det['confidence']:.2f}"
        cv2.putText(img, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return img

def visualize_job(job_id: str, output_dir: str = "app/output", image_dir: str = None):
    """
    Visualize analysis results for a job

    Args:
        job_id: Job ID to visualize
        output_dir: Output directory for visualizations
    """
    import requests

    # Get job result
    print(f"Fetching job {job_id}...")
    response = requests.get(f"http://localhost:8000/api/v1/analyze/{job_id}")

    if response.status_code != 200:
        print(f"Error: Failed to get job {job_id}")
        print(response.text)
        return

    job_data = response.json()

    if job_data['status'] != 'completed':
        print(f"Job status: {job_data['status']}")
        if job_data.get('error'):
            print(f"Error: {job_data['error']}")
        return

    result = job_data.get('result')
    if not result:
        print("No result data available")
        return

    # Create output directory
    output_path = Path(output_dir) / job_id
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_path}")

    # Save result JSON
    with open(output_path / "result.json", 'w') as f:
        json.dump(result, f, indent=2)
    print(f"✓ Saved result.json")

    # Print summary
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)

    geometry = result.get('geometry', {})
    print(f"\nRoom Dimensions:")
    print(f"  Length: {geometry.get('length', {}).get('value', 0):.2f}m " +
          f"({geometry.get('length', {}).get('alternateUnits', {}).get('feet', 0):.1f} ft)")
    print(f"  Width:  {geometry.get('width', {}).get('value', 0):.2f}m " +
          f"({geometry.get('width', {}).get('alternateUnits', {}).get('feet', 0):.1f} ft)")
    print(f"  Height: {geometry.get('height', {}).get('value', 0):.2f}m " +
          f"({geometry.get('height', {}).get('alternateUnits', {}).get('feet', 0):.1f} ft)")

    objects = result.get('objects', [])
    print(f"\nDetected Objects: {len(objects)}")

    # Count by type
    object_counts = {}
    for obj in objects:
        obj_type = obj['type']
        object_counts[obj_type] = object_counts.get(obj_type, 0) + 1

    for obj_type, count in sorted(object_counts.items()):
        print(f"  - {obj_type}: {count}")

    # Create visualizations if images provided
    print("\n" + "="*60)
    if image_dir:
        visualize_segmentation(image_dir, output_path, result)
    else:
        print("Note: Pass --images <dir> to generate segmentation visualizations")
    print("="*60)

def get_class_color(class_name: str, idx: int) -> tuple:
    """Get a deterministic BGR color for an object class."""
    palette = [
        (0, 255, 0),    # green
        (255, 0, 0),    # blue
        (0, 0, 255),    # red
        (255, 255, 0),  # cyan
        (0, 255, 255),  # yellow
        (255, 0, 255),  # magenta
        (128, 255, 0),  # light green
        (255, 128, 0),  # light blue
        (0, 128, 255),  # orange
        (128, 0, 255),  # purple
    ]
    return palette[idx % len(palette)]


def visualize_segmentation(image_dir: str, output_path: Path, result: dict):
    """
    Run detection + segmentation on original images and save overlay visualizations.

    Args:
        image_dir: Directory containing original input images
        output_path: Directory to save visualizations
        result: API result dict (used for summary context)
    """
    import torch
    from app.config import get_settings
    from app.models.detector import load_detector_model
    from app.models.segmentation import load_segmentation_model

    settings = get_settings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Collect images
    img_dir = Path(image_dir)
    image_files = sorted(
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png"))
    )
    if not image_files:
        print(f"No images found in {image_dir}")
        return

    print(f"SEGMENTATION VISUALIZATION ({len(image_files)} images)")
    print("-" * 60)

    # Load models
    try:
        print("  Loading YOLO detector...")
        detector = load_detector_model(settings.models.detector, device)
    except Exception as e:
        print(f"  ERROR loading detector: {e}")
        return

    try:
        print("  Loading SAM segmentation model...")
        segmentor = load_segmentation_model(settings.models.segmentation, device)
        print(f"  SAM loaded (SAM2={segmentor.is_sam2}, model={'available' if segmentor.model else 'NONE - will use bbox fallback'})")
    except Exception as e:
        print(f"  ERROR loading segmentation model: {e}")
        return

    # Classes to ignore
    IGNORED_CLASSES = {'person', 'people', 'human'}

    for idx, img_path in enumerate(image_files, 1):
        print(f"\n  [{idx}/{len(image_files)}] {img_path.name}")

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"    Failed to read image")
            continue

        h, w = img.shape[:2]

        # Detect objects
        detections = detector.detect(img)
        detections = [d for d in detections if d['class'].lower() not in IGNORED_CLASSES]
        print(f"    Detected {len(detections)} objects")

        if not detections:
            # Save original with no overlay
            cv2.imwrite(str(output_path / f"{img_path.stem}_segmentation.jpg"), img)
            continue

        # Run SAM segmentation
        boxes = [d['bbox'] for d in detections]
        seg_results = segmentor.segment_from_boxes(img, boxes)

        # Build overlay
        overlay = img.copy()
        mask_overlay = np.zeros_like(img)

        # Assign a color per class
        class_color_map = {}
        color_idx = 0
        for det in detections:
            cls = det['class']
            if cls not in class_color_map:
                class_color_map[cls] = get_class_color(cls, color_idx)
                color_idx += 1

        # Draw masks
        for det, seg in zip(detections, seg_results):
            color = class_color_map[det['class']]
            mask = seg.get('mask')
            if mask is not None and np.any(mask):
                mask_overlay[mask] = color

        # Blend mask overlay with original (alpha = 0.4)
        alpha = 0.4
        blended = cv2.addWeighted(img, 1.0, mask_overlay, alpha, 0)

        # Draw bounding boxes and labels on top
        for det, seg in zip(detections, seg_results):
            color = class_color_map[det['class']]
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(blended, (x1, y1), (x2, y2), color, 2)

            score = seg.get('score', det['confidence'])
            label = f"{det['class']} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(blended, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(blended, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Save
        seg_path = output_path / f"{img_path.stem}_segmentation.jpg"
        cv2.imwrite(str(seg_path), blended)
        print(f"    Saved {seg_path.name}")

        # Also save a side-by-side (original | segmentation)
        combined = np.hstack([img, blended])
        combined_path = output_path / f"{img_path.stem}_seg_combined.jpg"
        cv2.imwrite(str(combined_path), combined)

    # Unload segmentation model to free GPU memory
    segmentor.unload()
    print(f"\n  Segmentation visualizations saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize RoomSurveyor analysis results')
    parser.add_argument('job_id', nargs='?', default=None,
                        help='Job ID to visualize (optional if using --segment-only)')
    parser.add_argument('--output', '-o', default='app/output', help='Output directory')
    parser.add_argument('--images', '-i', default=None,
                        help='Directory containing original images for segmentation visualization')
    parser.add_argument('--segment-only', action='store_true',
                        help='Run segmentation visualization on images without fetching API results')

    args = parser.parse_args()

    if args.segment_only:
        if not args.images:
            parser.error("--segment-only requires --images <dir>")
        output_path = Path(args.output) / "segmentation"
        output_path.mkdir(parents=True, exist_ok=True)
        visualize_segmentation(args.images, output_path, {})
    else:
        if not args.job_id:
            parser.error("job_id is required unless using --segment-only")
        visualize_job(args.job_id, args.output, args.images)
