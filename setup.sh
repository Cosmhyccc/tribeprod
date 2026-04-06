#!/bin/bash
# TribeVideos — Cloud Setup Script
# Run this once on a fresh Lambda Labs instance

set -e

echo "==> Installing system deps..."
sudo apt-get update -q
sudo apt-get install -y ffmpeg python3.11 python3.11-venv python3-pip git

echo "==> Creating venv..."
python3.11 -m venv backend/venv
source backend/venv/bin/activate

echo "==> Installing Python packages..."
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r backend/requirements.txt

echo "==> Installing TRIBE v2..."
pip install git+https://github.com/facebookresearch/tribev2.git

echo "==> Done! Now:"
echo "  1. Add your API key: cp .env.example .env && nano .env"
echo "  2. Start server:     cd backend && source venv/bin/activate && uvicorn main:app --host 0.0.0.0 --port 8000"
