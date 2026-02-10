# Room Vision Analysis Service

A Python microservice that analyzes conference room images/video to produce accurate 3D spatial data for device placement optimization.

## Features

- **Multi-Input Support**: Process 4+ images or 15-30 second videos
- **3D Spatial Analysis**: Room geometry, object detection, and spatial relationships
- **Accurate Measurements**: ±12 inches accuracy for dimensions and major furniture (Standard mode)
- **GPU Optimized**: Designed for RTX 4070 Mobile (8GB VRAM) but works with other CUDA GPUs
- **Smart Deduplication**: Per-frame YOLO at full resolution for best recall,
  with panorama-space dedup (ORB homographies) to eliminate duplicates when
  a panoramic stitch is available. Falls back to 2D IoU + 3D proximity dedup
  when stitching fails.
- **Multi-Pass Video**: Two 360-rotation videos at different tilt angles
  (level + ~30 down) for full vertical coverage. Each pass gets full keyframe
  count for complete angular coverage.
- **Three Processing Modes**:
  - **Fast**: ~15 seconds, ±24-36 inch accuracy
  - **Standard**: ~60 seconds, ±12-18 inch accuracy (recommended)
  - **High Accuracy**: 2-5 minutes, ±6-12 inch accuracy (production only)

## Technology Stack

- **Framework**: FastAPI + Uvicorn
- **Depth Estimation**: Depth Anything V2 (Base model) - Required
- **Object Detection**: YOLO-World (Medium model) - Required
- **Segmentation**: SAM 2 (Small model) - Recommended (falls back to box masks if unavailable)
- **3D Reconstruction**: COLMAP (pycolmap) - Recommended (falls back to depth-only if unavailable)
- **ML Framework**: PyTorch with CUDA support (11.8, 12.1, or 13.0) - Required

## Requirements

### Hardware
- NVIDIA GPU with 8GB+ VRAM (tested on RTX 4070 Mobile)
- 16GB+ RAM recommended
- 50GB+ disk space (for models and data)

### Software
- **Python 3.11** (recommended) or **Python 3.12**
- **NVIDIA GPU drivers** (version 525+ for CUDA 11.8, or 550+ for CUDA 12.x)
- **CUDA Toolkit** (11.8, 12.1, or 13.0 - PyTorch is compatible with all)
- Git

### Platform
- **Linux** (Ubuntu 20.04+ recommended) - full support including SAM 2 and COLMAP
- **WSL2**: Use `./setup_wsl2.sh` from the project directory to copy to the Linux filesystem and install everything.

## Installation

### 1. Clone repository

```bash
git clone <repository-url>
cd RoomSurveyor
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Verify GPU

```bash
nvidia-smi
```

You should see your GPU and CUDA version (e.g., 11.8, 12.1, or 13.0).

### 4. Install PyTorch with CUDA (do this first)

**For CUDA 12.1+ / 13.0 (recommended):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**For CUDA 11.8:**
```bash
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu118
```

**Verify CUDA:**
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Optional: SAM 2 and COLMAP (recommended for best accuracy)

**SAM 2 (segmentation):**
```bash
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

**COLMAP (3D reconstruction):**
```bash
pip install pycolmap
```

Without these, the service uses fallbacks (box masks, depth-only reconstruction) with reduced accuracy (±24-36" vs ±12-18").

### 7. Verify installation

```bash
python -c "from app.config import get_settings; print('✓ Configuration loaded')"
```

### 8. Download models (~2.5GB, 5-10 minutes)

```bash
python scripts/download_models.py
```

## Configuration

Key settings in `config/local.yaml`:

```yaml
models:
  depth:
    name: "depth-anything/Depth-Anything-V2-Base-hf"
    precision: "fp16"
    device: "cuda"
  detector:
    name: "yolov8m-worldv2.pt"
    confidence_threshold: 0.25

processing:
  max_vram_gb: 6.0
  max_image_size: 1920
  modes:
    standard:
      keyframe_count: 12
      enable_reconstruction: true
      max_time_seconds: 60
```

## Usage

### Start the service

```bash
./start.sh
```

Or with Make:
```bash
make dev
```

Or manually:
```bash
source venv/bin/activate
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Service runs at `http://localhost:8000`. API docs: `http://localhost:8000/docs`.

### Quick test with images

```bash
# Ensure service is running, then:
./analyze_images.sh ./path/to/image/dir
# Or with mode: ./analyze_images.sh ./path/to/images standard
```

### Quick test with video

```bash
./analyze_video.sh /path/to/video.mp4
```

### Health check

```bash
curl http://localhost:8000/health
```

### Create analysis job (API)

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d @request.json
```

Request format (`request.json`) for images:
```json
{
  "mode": "standard",
  "inputType": "images",
  "images": [
    { "data": "base64_encoded_image_data", "format": "jpeg" }
  ]
}
```

### Get result

```bash
curl http://localhost:8000/api/v1/analyze/{jobId}
```

### Unit tests

```bash
pytest tests/ -v
```

## Output format

- **Room geometry**: Dimensions (length, width, height), floor area, volume, wall planes
- **Detected objects**: Type, 3D bounding box, confidence
- **Placeable surfaces**: Type, position, dimensions, orientation
- **Spatial relationships**: Object-to-object relationships and distances
- **Metadata**: Processing mode, models used, calibration method, warnings

Coordinate system: origin at back-left floor corner; +X right, +Y front, +Z up. Units: meters (with feet/inches in metadata).

## Troubleshooting

### CUDA not available

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'Available: {torch.cuda.is_available()}')"
```

If CUDA is `None`, reinstall PyTorch with the CUDA index URL (step 4).

### Out of memory

In `config/local.yaml` reduce `max_vram_gb` and `max_image_size`, or use Fast mode.

### Model download fails

Retry `python scripts/download_models.py`. Ensure HuggingFace is not blocked by firewall.

### SAM 2 / COLMAP install issues

Service runs without them using fallbacks. For SAM 2 from source:
```bash
git clone https://github.com/facebookresearch/segment-anything-2.git
cd segment-anything-2 && pip install -e .
```

### Service won't start

- **Config not found**: Ensure you're in project root and `config/local.yaml` exists.
- **ModuleNotFoundError**: Run from project root: `python -m uvicorn app.main:app --reload`
- **Port in use**: Use `--port 8001` (or another port).

### First request slow

Normal: first request loads models into GPU (2-3 minutes). Later requests are much faster.

## Performance

Tested on RTX 4070 Mobile (8GB VRAM):

| Mode     | Time   | Accuracy   | Memory |
|----------|--------|------------|--------|
| Fast     | ~15s   | ±24-36"    | ~4GB   |
| Standard | ~60s   | ±12-18"    | ~5.5GB |
| High     | ~180s  | ±6-12"     | ~7GB   |

## Project structure

```
RoomSurveyor/
├── app/
│   ├── api/           # Routes and schemas
│   ├── core/          # Pipeline, jobs
│   ├── models/        # Model wrappers
│   ├── preprocessing/
│   ├── processing/
│   ├── output/
│   └── utils/
├── config/
├── scripts/
├── tests/
├── start.sh
├── analyze_images.sh
├── analyze_video.sh
├── Makefile
└── requirements.txt
```

## License

[Your License Here]

## API documentation

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
