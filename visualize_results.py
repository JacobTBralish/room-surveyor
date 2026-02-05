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

def visualize_job(job_id: str, output_dir: str = "app/output"):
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

    # Create visualizations summary
    print("\n" + "="*60)
    print("Note: Image visualizations require original images")
    print("To add visualizations, re-run analysis with debug mode")
    print("="*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize RoomSurveyor analysis results')
    parser.add_argument('job_id', help='Job ID to visualize')
    parser.add_argument('--output', '-o', default='app/output', help='Output directory')

    args = parser.parse_args()

    visualize_job(args.job_id, args.output)
