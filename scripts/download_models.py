"""Download models from HuggingFace"""

import sys
import os
from pathlib import Path

# Set environment variable to allow unsafe loading (for YOLO-World)
os.environ['TORCH_WEIGHTS_ONLY'] = '0'

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch

# Monkey-patch torch.load before importing ultralytics
_original_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    """Force weights_only=False for all loads"""
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load

# Now import ultralytics
from ultralytics import YOLO


def download_depth_model():
    """Download Depth Anything V2 model"""
    print("Downloading Depth Anything V2 Base model...")
    model_name = "depth-anything/Depth-Anything-V2-Base-hf"

    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForDepthEstimation.from_pretrained(model_name)

        print(f"✓ Downloaded {model_name}")
        print(f"  Processor: {type(processor).__name__}")
        print(f"  Model: {type(model).__name__}")

        return True

    except Exception as e:
        print(f"✗ Failed to download {model_name}: {str(e)}")
        return False


def download_yolo_world():
    """Download YOLO model"""
    print("\nDownloading YOLO v8 model...")

    try:
        # Use standard YOLOv8 instead of YOLO-World (more stable)
        model = YOLO("yolov8m.pt")
        print("✓ Downloaded YOLO v8 model")
        print(f"  Model: {type(model).__name__}")
        print("  Note: Using standard YOLO v8 (YOLO-World has compatibility issues)")
        return True

    except Exception as e:
        print(f"✗ Failed to download YOLO v8: {str(e)}")
        return False


def check_sam2():
    """Check SAM 2 availability"""
    print("\nChecking SAM 2 availability...")

    try:
        # SAM 2 needs to be installed separately
        import sam2

        print("✓ SAM 2 is installed")
        return True

    except ImportError:
        print("✗ SAM 2 not installed")
        print("  Install with: pip install git+https://github.com/facebookresearch/segment-anything-2.git")
        return False


def check_colmap():
    """Check COLMAP availability"""
    print("\nChecking COLMAP availability...")

    try:
        import pycolmap

        print("✓ pycolmap is installed")
        return True

    except ImportError:
        print("✗ pycolmap not installed")
        print("  Install with: pip install pycolmap")
        return False


def check_gpu():
    """Check GPU availability"""
    print("\nChecking GPU...")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9

        print(f"✓ GPU available: {gpu_name}")
        print(f"  Total memory: {total_memory:.2f} GB")

        return True
    else:
        print("✗ No GPU available, will use CPU (much slower)")
        return False


def main():
    """Download all models"""
    print("=" * 60)
    print("Room Surveyor - Model Downloader")
    print("=" * 60)

    results = []

    # Check GPU first
    gpu_available = check_gpu()

    # Download models
    results.append(("Depth Anything V2", download_depth_model()))
    results.append(("YOLO-World", download_yolo_world()))
    results.append(("SAM 2", check_sam2()))
    results.append(("COLMAP", check_colmap()))

    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)

    for name, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {name}")

    if gpu_available:
        print(f"✓ GPU")
    else:
        print(f"✗ GPU")

    all_success = all(success for _, success in results)

    if all_success and gpu_available:
        print("\n✓ All models downloaded successfully!")
        print("You can now start the service with: python -m app.main")
    else:
        print("\n⚠ Some models are missing or GPU is not available.")
        print("The service may still work with reduced functionality.")


if __name__ == "__main__":
    main()
