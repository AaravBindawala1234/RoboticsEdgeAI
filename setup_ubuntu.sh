#!/usr/bin/env bash
# =============================================================================
# Drone Analysis System — Ubuntu 22.04 Setup Script
# RTX 4060 Laptop / 8 GB VRAM / 12th Gen Intel i7-12650H
# =============================================================================
# Run once:  chmod +x setup_ubuntu.sh && ./setup_ubuntu.sh
# =============================================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

echo ""
echo "============================================================"
echo "  DRONE ANALYSIS SYSTEM — UBUNTU SETUP"
echo "============================================================"
echo ""

# ── 0. Sanity checks ──────────────────────────────────────────────────────────
[[ "$(id -u)" -eq 0 ]] && error "Do NOT run as root. Run as your normal user."

info "Checking Python version..."
python3 --version | grep -E "3\.(9|10|11|12)" \
  || error "Python 3.9–3.12 required. Install with: sudo apt install python3.11"

info "Checking NVIDIA driver..."
if ! command -v nvidia-smi &>/dev/null; then
  error "nvidia-smi not found. Install NVIDIA drivers first:\n  ubuntu-drivers autoinstall && reboot"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
success "NVIDIA driver OK"

# ── 1. System packages ────────────────────────────────────────────────────────
info "Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y \
  python3-pip python3-venv python3-dev \
  libopencv-dev python3-opencv \
  v4l-utils                         `# V4L2 camera tools` \
  ffmpeg                            `# Video codec support` \
  pulseaudio-utils                  `# paplay for alert sounds` \
  libsndfile1 \
  build-essential ninja-build cmake  `# needed by flash-attn` \
  git curl wget
success "System packages installed"

# ── 2. Python virtual environment ─────────────────────────────────────────────
VENV_DIR="$(pwd)/venv"
if [[ ! -d "$VENV_DIR" ]]; then
  info "Creating Python virtual environment at $VENV_DIR ..."
  python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
success "Virtual environment activated"

# Upgrade pip/wheel inside venv
pip install --upgrade pip wheel setuptools -q

# ── 3. PyTorch with CUDA 12.1 ─────────────────────────────────────────────────
info "Installing PyTorch 2.x with CUDA 12.1..."
# RTX 4060 is Ada Lovelace (sm_89); CUDA 12.1 wheels work on CUDA 12.x drivers
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu121 -q
python3 -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available — check driver / PyTorch mismatch'
print(f'  PyTorch {torch.__version__}  |  CUDA {torch.version.cuda}  |  GPU: {torch.cuda.get_device_name(0)}')
"
success "PyTorch + CUDA OK"

# ── 4. Core ML packages ───────────────────────────────────────────────────────
info "Installing ultralytics (YOLO-World)..."
pip install ultralytics -q
success "ultralytics OK"

info "Installing HuggingFace stack..."
pip install \
  transformers>=4.45.0 \
  accelerate>=0.30.0 \
  tokenizers \
  sentencepiece \
  protobuf \
  -q
success "HuggingFace stack OK"

# ── 5. AutoAWQ (pre-quantised model loader) ───────────────────────────────────
info "Installing AutoAWQ (for Qwen2-VL-7B AWQ weights)..."
# autoawq ships pre-built CUDA wheels; no compilation needed
pip install autoawq -q
python3 -c "import awq; print(f'  AutoAWQ {awq.__version__}')" 2>/dev/null \
  || warn "AutoAWQ import check failed — will fall back to bitsandbytes NF4"
success "AutoAWQ OK (or will use bitsandbytes fallback)"

# ── 6. bitsandbytes (NF4 fallback quantisation) ───────────────────────────────
info "Installing bitsandbytes (NF4 fallback)..."
pip install bitsandbytes -q
python3 -c "import bitsandbytes; print(f'  bitsandbytes {bitsandbytes.__version__}')" \
  && success "bitsandbytes OK" \
  || warn "bitsandbytes not available — autoawq is still the primary backend"

# ── 7. Qwen2-VL processor utilities ──────────────────────────────────────────
info "Installing qwen-vl-utils..."
pip install qwen-vl-utils -q
success "qwen-vl-utils OK"

# ── 8. flash-attention-2 (optional but recommended — ~40% faster decode) ───────
info "Installing flash-attention-2..."
info "(This compiles CUDA kernels — takes 5–15 minutes. Worth it for throughput.)"
echo "  To skip: Ctrl+C now and re-run with SKIP_FLASH=1 ./setup_ubuntu.sh"
sleep 3
if [[ "${SKIP_FLASH:-0}" == "1" ]]; then
  warn "Skipping flash-attention-2 (SKIP_FLASH=1)"
else
  # Pre-built wheel for torch 2.x + CUDA 12 — avoids 15-min compile
  pip install flash-attn --no-build-isolation -q \
    && success "flash-attention-2 installed (pre-built)" \
    || {
      warn "Pre-built wheel failed — compiling from source (slow)..."
      MAX_JOBS=4 pip install flash-attn --no-build-isolation \
        && success "flash-attention-2 compiled and installed" \
        || warn "flash-attention-2 failed — will use sdpa attention (still fast enough)"
    }
fi

# ── 9a. Intel RealSense SDK (optional) ───────────────────────────────────────
# Skip this block if you're not using a RealSense camera.
if [[ "${SKIP_REALSENSE:-0}" != "1" ]]; then
  info "Installing Intel RealSense SDK (librealsense2)…"
  info "  Skip with: SKIP_REALSENSE=1 ./setup_ubuntu.sh"

  # Add GPG key first, then the repo
  sudo mkdir -p /etc/apt/keyrings
  sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-key F6E65AC044F831AC80A06380FB0B24895113F120 2>/dev/null \
    || sudo apt-key adv --keyserver hkp://keyserver.ubuntu.com:80 --recv-key F6E65AC044F831AC80A06380FB0B24895113F120

  echo "deb https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main" \
    | sudo tee /etc/apt/sources.list.d/librealsense.list

  sudo apt-get update -qq
  sudo apt-get install -y librealsense2-dkms librealsense2-utils librealsense2-dev 2>/dev/null \
    || warn "librealsense2 system packages failed — using pip-only install instead"

  # Python bindings via pip (works even if the apt packages above failed)
  pip install pyrealsense2 -q
  python3 -c "import pyrealsense2 as rs; print(f'  pyrealsense2 {rs.__version__}')" \
    && success "RealSense Python bindings OK" \
    || warn "pyrealsense2 import failed"
else
  warn "Skipping RealSense SDK (SKIP_REALSENSE=1)"
fi


info "Installing remaining dependencies..."
pip install \
  opencv-python>=4.8.0 \
  Pillow>=10.0.0 \
  numpy>=1.24.0 \
  tqdm \
  -q
success "All dependencies installed"

# ── 10. Pre-download YOLO-World model ─────────────────────────────────────────
info "Pre-downloading YOLOv8m-World weights (~50 MB)..."
python3 -c "
from ultralytics import YOLOWorld
m = YOLOWorld('yolov8m-worldv2.pt')
print('  yolov8m-worldv2.pt  OK')
"
success "YOLO-World weights cached"

# ── 11. Verify HuggingFace can reach model repo ────────────────────────────────
info "Verifying Qwen2-VL-7B model access (listing config only, ~2 MB)..."
python3 -c "
from huggingface_hub import hf_hub_download
try:
    hf_hub_download('Qwen/Qwen2-VL-7B-Instruct', 'config.json')
    print('  Qwen2-VL-7B reachable on HuggingFace Hub')
except Exception as e:
    print(f'  Warning: {e}')
    print('  Model will download on first run (~8 GB). Ensure internet access.')
"

# ── 12. Camera / V4L2 check ───────────────────────────────────────────────────
info "Checking V4L2 video devices..."
if ls /dev/video* &>/dev/null; then
  echo "  Found:"
  v4l2-ctl --list-devices 2>/dev/null | head -20 || ls /dev/video*
  echo ""
  echo "  Run: python find_camera.py   to identify your Walksnail capture device"
else
  warn "No /dev/video* devices found. Connect your HDMI capture card."
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  SETUP COMPLETE"
echo "============================================================"
echo ""
echo "  Virtual env : $VENV_DIR"
echo "  Activate   : source venv/bin/activate"
echo ""
echo "  Next steps:"
echo "    1. Identify your capture device:"
echo "         python find_camera.py"
echo ""
echo "    2. Edit config.py  (set video_source index)"
echo ""
echo "    3. Run the system:"
echo "         python main.py"
echo "         python main.py --use-case military"
echo "         python main.py --vram-check"
echo "         python main.py --no-vlm      # detection only, no model load"
echo ""
echo "    First run will download Qwen2-VL-7B-AWQ weights (~8 GB)."
echo "    Subsequent runs load from HuggingFace cache (~10 s)."
echo ""