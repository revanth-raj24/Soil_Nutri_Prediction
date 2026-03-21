#!/bin/bash
# setup_rpi.sh - Setup script for Raspberry Pi 4B (64-bit OS required)

set -e

echo "=========================================================="
echo "  Setting up Soil Nutrients Prediction for Raspberry Pi 4B"
echo "=========================================================="

# 1. Update system packages
echo "[1/4] Updating system packages..."
sudo apt-get update && sudo apt-get upgrade -y

# 2. Install core system dependencies for scientific Python on ARM
echo "[2/4] Installing dependencies for building wheels / scientific computing..."
sudo apt-get install -y python3-pip python3-venv build-essential libatlas-base-dev \
                        gfortran libopenblas-dev pybind11-dev python3-dev \
                        libgomp1

# 3. Create a python virtual environment
echo "[3/4] Creating virtual environment (.venv)..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel

# 4. Install requirements.
# NOTE: PiWheels (https://www.piwheels.org/) provides pre-compiled arm64 binaries.
echo "[4/4] Installing Python requirements..."
# Install heavy ML deps first, which are usually available as wheels or system packages
pip install numpy pandas scikit-learn scipy joblib openpyxl pyyaml matplotlib seaborn

# Install boosting libraries (these might take longer if they have to build from source on older OS versions)
echo "Installing LightGBM and XGBoost..."
pip install lightgbm xgboost

echo "=========================================================="
echo "  ✅ Setup Complete!"
echo "  To run predictions: "
echo "    source .venv/bin/activate"
echo "    python predict.py"
echo "=========================================================="
