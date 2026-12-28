#!/usr/bin/env bash
# One-time setup on 64-bit Raspberry Pi OS (Bookworm or Trixie). Run from the pi/ folder:  bash setup_pi.sh
# Everything Python goes into pi/.venv, so nothing already on the Pi is replaced.
set -e
cd "$(dirname "$0")"

if [ "$(uname -m)" != "aarch64" ] || [ "$(getconf LONG_BIT)" != "64" ]; then
  echo "This Pi runs a 32-bit system. The AI packages need 64-bit Raspberry Pi OS. Stopping; nothing was changed."
  exit 1
fi
FREE_GB=$(( $(df --output=avail -k . | tail -1) / 1024 / 1024 ))
if [ "$FREE_GB" -lt 6 ]; then
  echo "Only ${FREE_GB} GB free. About 6 GB is needed. Stopping; nothing was changed."
  exit 1
fi

sudo apt update
sudo apt install -y python3-venv unzip
sudo apt install -y python3-picamera2 || echo "Pi Camera library not installed (only needed for a Pi Camera)"

# --system-site-packages lets the venv use the apt-installed picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# newer systems keep /tmp in memory, which is too small for these downloads
mkdir -p .tmp && export TMPDIR="$PWD/.tmp"

pip install --upgrade pip
# CPU-only PyTorch: avoids downloading several GB of NVIDIA files the Pi cannot use
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics pyyaml pyserial streamlit pandas onnxruntime ai-edge-litert ncnn
rm -rf .tmp

# allow serial access to the ESP32 without sudo (takes effect after logout/login)
sudo usermod -aG dialout "$USER"

mkdir -p models data results
python -c "import torch, ultralytics, onnxruntime, ncnn, ai_edge_litert, cv2; print('All packages work')"
echo
echo "Done. Next: unzip pi_models.zip into pi/models/, then"
echo "  source .venv/bin/activate"
echo "  python inspector.py --source models/test_boards --headless --no-serial"
