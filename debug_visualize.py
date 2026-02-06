#!/usr/bin/env python3
"""
Debug visualization - process images and save visualizations
Shows: detections, depth maps, segmentation
"""

import sys
import cv2
import numpy as np
from pathlib import Path
import argparse
import torch

def visualize_images(image_dir: str, output_dir: str = "debug_output"):
    """
    Process images and create visualizations

    Args:
        image_dir: Directory containing images
        output_dir: Output directory for visualizations
    """
    from app.config import get_settings
    from app.models.detector import load_detector_model
    from app.models.depth import load_depth_model

    print("="*60)
    print("RoomSurveyor Debug Visualization")
    print("="*60)

    # Load settings
    settings = get_settings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice: {device}")
    print(f"Input: {image_dir}")
    print(f"Output: {output_dir}")

    # Create output directory (clean if exists)
    output_path = Path(output_dir)
    if output_path.exists():
        import shutil
        shutil.rmtree(output_path)
        print(f"\nCleaned previous output directory")
    output_path.mkdir(parents=True, exist_ok=True)

    # Get images
    image_files = sorted(
        list(Path(image_dir).glob("*.jpg")) +
        list(Path(image_dir).glob("*.jpeg")) +
        list(Path(image_dir).glob("*.png"))
    )

    if not image_files:
        print(f"\nError: No images found in {image_dir}")
        return

    print(f"\nFound {len(image_files)} images")

    # Load models
    print("\nLoading models...")
    print("  - Loading YOLO detector...")
    detector = load_detector_model(settings.models.detector, device)

    print("  - Loading depth model...")
    depth_model = load_depth_model(settings.models.depth, device)

    print("\n" + "="*60)
    print("Processing Images")
    print("="*60)

    # Process each image
    for idx, img_path in enumerate(image_files, 1):
        print(f"\n[{idx}/{len(image_files)}] {img_path.name}")

        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  ✗ Failed to read image")
            continue

        h, w = img.shape[:2]
        print(f"  Size: {w}x{h}")

        # 1. Object Detection
        print("  Running detection...")
        detections = detector.detect(img)
        print(f"  Detected {len(detections)} objects")

        # Draw detections
        img_det = img.copy()
        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)

            # Draw box
            color = (0, 255, 0)
            cv2.rectangle(img_det, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{det['class']} {det['confidence']:.2f}"
            cv2.putText(img_det, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Save detection visualization
        det_path = output_path / f"{img_path.stem}_detections.jpg"
        cv2.imwrite(str(det_path), img_det)
        print(f"  ✓ Saved {det_path.name}")

        # 2. Depth Estimation
        print("  Running depth estimation...")

        # Get depth map (depth model expects BGR numpy array)
        depth_map = depth_model.predict(img)

        # Depth map is metric (0.3–8m+), normalize to 0-1 before colormap
        depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        depth_vis = (depth_norm * 255).astype(np.uint8)

        # Apply colormap
        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)

        # Save depth visualization
        depth_path = output_path / f"{img_path.stem}_depth.jpg"
        cv2.imwrite(str(depth_path), depth_colored)
        print(f"  ✓ Saved {depth_path.name}")

        # Create side-by-side comparison
        # Resize depth to match original
        depth_resized = cv2.resize(depth_colored, (w, h))

        # Stack horizontally
        combined = np.hstack([img, depth_resized])
        combined_path = output_path / f"{img_path.stem}_combined.jpg"
        cv2.imwrite(str(combined_path), combined)
        print(f"  ✓ Saved {combined_path.name}")

        # Print detection summary
        if detections:
            print(f"\n  Detections:")
            for det in detections:
                print(f"    - {det['class']}: {det['confidence']:.2%}")

    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)
    print(f"\nVisualizations saved to: {output_path}")
    print("\nGenerated files:")
    print("  - *_detections.jpg  : Objects with bounding boxes")
    print("  - *_depth.jpg       : Depth map (closer=purple, farther=yellow)")
    print("  - *_combined.jpg    : Original + Depth side-by-side")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Visualize RoomSurveyor processing steps'
    )
    parser.add_argument('image_dir', help='Directory containing images')
    parser.add_argument('--output', '-o', default='debug_output',
                       help='Output directory (default: debug_output)')

    args = parser.parse_args()

    visualize_images(args.image_dir, args.output)
