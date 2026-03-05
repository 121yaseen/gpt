#!/bin/bash

#chmod +x setup.sh

set -e  # exit on any error

echo "======================================"
echo "       GPT Training Setup Script      "
echo "======================================"

# ── 1. Check NVIDIA drivers ────────────────────────────────────────────────
echo ""
echo "[1/5] Checking NVIDIA drivers..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found. Please install NVIDIA drivers first."
    echo "  Ubuntu: sudo apt install nvidia-driver-535"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "NVIDIA drivers OK."

# ── 2. Check Python 3 ─────────────────────────────────────────────────────
echo ""
echo "[2/5] Checking Python 3..."
if ! command -v python3 &> /dev/null; then
    echo "Python3 not found. Installing..."
    sudo apt update && sudo apt install -y python3 python3-pip python3-venv
fi
PYTHON_VERSION=$(python3 --version)
echo "$PYTHON_VERSION found."

# ── 3. Create virtual environment ─────────────────────────────────────────
echo ""
echo "[3/5] Setting up virtual environment..."
VENV_DIR="venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating venv at ./$VENV_DIR ..."
    python3 -m venv $VENV_DIR
    echo "Venv created."
else
    echo "Venv already exists, skipping creation."
fi

# Activate venv
source $VENV_DIR/bin/activate
echo "Venv activated."

# ── 4. Detect CUDA version and install PyTorch ────────────────────────────
echo ""
echo "[4/5] Installing PyTorch with CUDA support..."

# Check if torch is already installed
if python3 -c "import torch; print('PyTorch', torch.__version__, 'already installed')" 2>/dev/null; then
    echo "Skipping PyTorch install."
else
    # Detect CUDA version from nvidia-smi
    CUDA_VERSION=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+" | head -1)
    echo "Detected CUDA version: $CUDA_VERSION"

    # Map CUDA version to PyTorch wheel
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1)
    CUDA_MINOR=$(echo $CUDA_VERSION | cut -d. -f2)

    if [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 4 ]; then
        TORCH_CUDA="cu124"
    elif [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 1 ]; then
        TORCH_CUDA="cu121"
    elif [ "$CUDA_MAJOR" -ge 11 ] && [ "$CUDA_MINOR" -ge 8 ]; then
        TORCH_CUDA="cu118"
    else
        echo "WARNING: CUDA $CUDA_VERSION may not be supported. Defaulting to cu121."
        TORCH_CUDA="cu121"
    fi

    echo "Installing PyTorch for $TORCH_CUDA..."
    pip install --upgrade pip
    pip install torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/$TORCH_CUDA
fi

# ── 5. Verify GPU is accessible from PyTorch ──────────────────────────────
echo ""
echo "[5/5] Verifying PyTorch CUDA access..."
python3 -c "
import torch
if torch.cuda.is_available():
    print('GPU detected:', torch.cuda.get_device_name(0))
    print('VRAM:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')
    print('PyTorch CUDA: OK')
else:
    print('WARNING: torch.cuda.is_available() returned False.')
    print('Training will run on CPU and will be very slow.')
"

# ── Done ──────────────────────────────────────────────────────────────────
echo ""
echo "======================================"
echo "  Setup complete!"
echo "  To start training:"
echo "    source venv/bin/activate"
echo "    python3 gpt_optimized.py"
echo "======================================"