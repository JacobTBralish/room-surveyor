#!/bin/bash
# RoomSurveyor WSL2 Setup Script
# Run this from WSL2 when your project lives on the Windows filesystem (e.g. /mnt/c/...)
# to copy the project to the Linux filesystem and install everything.

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}================================${NC}"
echo -e "${GREEN}RoomSurveyor WSL2 Setup${NC}"
echo -e "${GREEN}================================${NC}"
echo ""

# Detect project root (directory containing this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WINDOWS_PATH="$SCRIPT_DIR"
LINUX_PATH="$HOME/RoomSurveyor"

echo -e "${YELLOW}[1/9] Copying project to ~/RoomSurveyor...${NC}"
mkdir -p "$LINUX_PATH"
rsync -av --progress \
    --exclude='venv' \
    --exclude='venv_ubuntu' \
    --exclude='models' \
    --exclude='logs' \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    "$WINDOWS_PATH/" "$LINUX_PATH/" 2>/dev/null || {
    echo "rsync not available, using cp..."
    cp -r "$WINDOWS_PATH"/app "$WINDOWS_PATH"/config "$WINDOWS_PATH"/scripts "$WINDOWS_PATH"/tests \
          "$WINDOWS_PATH"/*.py "$WINDOWS_PATH"/*.txt "$WINDOWS_PATH"/*.md "$WINDOWS_PATH"/*.yml "$WINDOWS_PATH"/*.yaml \
          "$WINDOWS_PATH"/*.sh "$WINDOWS_PATH"/Makefile "$WINDOWS_PATH"/.dockerignore "$WINDOWS_PATH"/.gitignore \
          "$LINUX_PATH/" 2>/dev/null || true
}
cd "$LINUX_PATH"
echo -e "${GREEN}✓ Project copied${NC}"
echo ""

echo -e "${YELLOW}[2/9] Updating system packages...${NC}"
sudo apt update
echo -e "${GREEN}✓ Done${NC}"
echo ""

echo -e "${YELLOW}[3/9] Installing Python 3.11 and build tools...${NC}"
if ! apt-cache show python3.11 &>/dev/null; then
    sudo apt install -y software-properties-common
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt update
fi
sudo apt install -y python3.11 python3.11-venv python3-pip build-essential git
echo -e "${GREEN}✓ Python 3.11 installed${NC}"
echo ""

echo -e "${YELLOW}[4/9] Creating virtual environment...${NC}"
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
echo -e "${GREEN}✓ Venv created${NC}"
echo ""

echo -e "${YELLOW}[5/9] Checking GPU/CUDA...${NC}"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi
    echo -e "${GREEN}✓ NVIDIA GPU detected${NC}"
else
    echo -e "${YELLOW}⚠ nvidia-smi not found. Install Windows NVIDIA drivers and run: wsl --update${NC}"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    [[ $REPLY =~ ^[Yy]$ ]] || exit 1
fi
echo ""

echo -e "${YELLOW}[6/9] Installing PyTorch with CUDA...${NC}"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
echo -e "${GREEN}✓ PyTorch installed${NC}"
echo ""

echo -e "${YELLOW}[7/9] Installing dependencies...${NC}"
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/segment-anything-2.git || echo -e "${YELLOW}⚠ SAM 2 failed (optional)${NC}"
pip install pycolmap || echo -e "${YELLOW}⚠ pycolmap failed (optional)${NC}"
echo -e "${GREEN}✓ Dependencies installed${NC}"
echo ""

echo -e "${YELLOW}[8/9] Downloading models (~2.5GB)...${NC}"
python scripts/download_models.py
echo -e "${GREEN}✓ Models downloaded${NC}"
echo ""

echo -e "${YELLOW}[9/9] Verifying...${NC}"
python -c "
import torch
print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')
try: import pycolmap; print('COLMAP: OK')
except: print('COLMAP: not available')
try: import sam2; print('SAM 2: OK')
except: print('SAM 2: not available')
"
echo -e "${GREEN}================================${NC}"
echo -e "${GREEN}Setup complete${NC}"
echo -e "${GREEN}================================${NC}"
echo ""
echo "Next: cd ~/RoomSurveyor && source venv/bin/activate && ./start.sh"
echo "API: http://localhost:8000/docs"
