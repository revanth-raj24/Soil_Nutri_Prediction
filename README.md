# Soil Nutrient Prediction ML Pipeline

## Overview
This repository contains a production-ready machine learning pipeline for predicting 12 essential soil nutrient concentrations using 21-wavelength Near-Infrared (NIR) spectral reflectance readings (200–940 nm). The system automatically trains, evaluates, and selects the best statistical models for each nutrient and maps the predictions into actionable agronomic advice.

## Problem Statement
Traditional soil nutrient analysis is slow, expensive, and requires destructive chemical testing. This project provides a non-destructive alternative using NIR spectroscopy. By training machine learning models on spectral signatures, we can rapidly predict soil health indicators (N, P₂O₅, K, OC, Ca, Mg, S, Fe, Mn, Zn, Cu, B) to evaluate true fertility potential and provide localized fertiliser action plans (LOW / MEDIUM / HIGH).

## Folder Structure
```text
project_root/
├── src/                  # Flattened modular source code
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── gpu_utils.py
│   └── visualise.py
├── data/
│   └── raw/              # Input dataset directory
├── models/
│   └── saved_models/     # Stored .joblib trained pipelines
├── reports/
│   └── figures/          # Training performance graphs
├── notebooks/            # Jupyter scratchpads for EDA
├── configs/              # Hyperparameter and agronomic threshold configurations
├── requirements.txt      # Python environment dependencies
├── setup_rpi.sh          # Setup script for Raspberry Pi 4B
├── predict.py            # Production inference entry point (Edge)
└── README.md             # Documentation
```

## Setup Instructions
The pipeline is designed to be lightweight and deployable across CPU and GPU hardware.

**1. Create a Virtual Environment**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install Dependencies**
```bash
pip install -r requirements.txt
```

*(Note: For GPU acceleration on x86 machines, ensure your CUDA drivers correspond with your specific `xgboost` or RAPIDS packages).*

### Raspberry Pi 4B Deployment
To run this pipeline efficiently on a Raspberry Pi 4B (64-bit OS required):

1. **Run the setup script**:
   ```bash
   ./setup_rpi.sh
   ```
   *This script automatically updates the system, installs required ARM compilers (`build-essential`, `gfortran`, `libopenblas-dev`), sets up your `.venv`, and compiles any heavy ML dependencies correctly for the RPi's architecture.*

2. **Hardware Considerations**:
   - `predict.py` operates sequentially on a per-nutrient basis. This effectively prevents the system from triggering OOM (Out Of Memory) exceptions on the 2GB or 4GB RPi models during edge inference.
   - For training (`src/train.py`), it is heavily advised to swap onto an x86 machine or use the 8GB RPi4 model due to the parallel structure of LightGBM/XGBoost.

## Model Details
The system utilizes an ensemble competitive approach per nutrient target:
1. **LightGBM** - Efficient gradient boosting framework
2. **XGBoost** - Robust gradient boosted decision trees
3. **Random Forest** - Resilient parallel ensemble learning
4. **Partial Least Squares Regression (PLSR)** - The industry gold-standard linear baseline for overcoming complex spectroscopic noise.
5. **Regularized Baselines (Ridge, ElasticNet)** - To rigorously anchor trace-nutrient variance and prevent over-fitting mathematically.

**Preprocessing Pipeline:**
Standard Normal Variate (SNV) → Savitzky-Golay 1st Derivative (Smoothing) → Standard Scaler.

## How to Run Inference

1. Store your target soil file (containing spectral bands) in `data/raw/`
2. Open `predict.py` and assign `INPUT_FILE` to your target file path.
3. Run the inference engine:
```bash
python3 predict.py
```
The resulting predictions and agronomic advice will be saved automatically to `reports/predictions.csv`.

*(To retrain the models from scratch on new data, point `TRAINING_FILE` in `src/train.py` to your labeled dataset and run `python3 -m src.train` from the project root.)*
