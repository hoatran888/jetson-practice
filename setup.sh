#!/usr/bin/env bash
# One-time setup for jetson-practice on a JetPack 6.x Jetson Orin Nano.
# Run line by line if you'd rather understand each step than blast through.
set -e

echo "=== System packages ==="
sudo apt update
sudo apt install -y python3-pip python3-venv ffmpeg \
                    libopencv-dev python3-opencv \
                    mosquitto mosquitto-clients

echo "=== Jetson live monitoring ==="
sudo pip3 install -U jetson-stats
# After install, restart your shell, then run: jtop

echo "=== Python deps ==="
# NOTE: PyTorch on Jetson requires the special NVIDIA-built wheel, NOT pip's generic one.
# Pick the wheel that matches your JetPack version from:
#   https://developer.download.nvidia.com/compute/redist/jp/
# Example below is for JetPack 6.0 / Python 3.10. ADJUST FOR YOUR SETUP.
TORCH_WHEEL="https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.3.0-cp310-cp310-linux_aarch64.whl"
pip3 install "$TORCH_WHEEL" || echo "torch install failed — get the right wheel URL for your JetPack version"

# Lightweight Python packages — safe to install with regular pip
pip3 install -r requirements.txt

echo "=== Verify ==="
python3 00_hello_jetson.py

echo ""
echo "Setup done. Next: python3 10_torch_gpu_speedup.py"
</content>
