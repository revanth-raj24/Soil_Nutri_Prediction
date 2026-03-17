# Soil Nutrient Prediction — Milestone 1

Predict **12 soil nutrient concentrations** from **21-wavelength NIR spectral reflectance** readings (200–940 nm) using machine learning.

Three models are trained and compared automatically per nutrient (LightGBM, XGBoost, Random Forest). The best model is selected and saved. All predictions include agronomic range classification (LOW / MEDIUM / HIGH) and fertiliser advice.

---

## Nutrients Predicted

| # | Nutrient | Unit     | LOW threshold | HIGH threshold |
|---|----------|----------|---------------|----------------|
| 1 | N        | kg/ha    | < 150         | ≥ 450          |
| 2 | P₂O₅     | kg/ha    | < 25          | ≥ 75           |
| 3 | K        | kg/ha    | < 100         | ≥ 280          |
| 4 | OC       | %        | < 0.5         | ≥ 1.5          |
| 5 | Ca       | meq/100g | < 2           | ≥ 10           |
| 6 | Mg       | meq/100g | < 0.5         | ≥ 2            |
| 7 | S        | kg/ha    | < 10          | ≥ 40           |
| 8 | Fe       | ppm      | < 4.5         | ≥ 10           |
| 9 | Mn       | ppm      | < 2           | ≥ 10           |
|10 | Zn       | ppm      | < 0.6         | ≥ 2            |
|11 | Cu       | ppm      | < 0.2         | ≥ 0.8          |
|12 | B        | ppm      | < 0.5         | ≥ 1            |

---

## Project Structure

```
soil-nutrients-v1/
├── data/
│   └── raw/                         ← place your CSV/Excel file here
├── models/
│   └── saved_models/                ← one .joblib pipeline per nutrient
├── reports/
│   └── figures/                     ← all plots saved here
├── notebooks/
│   └── 01_eda_and_exploration.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── train.py
│   └── visualise.py
├── configs/
│   └── config.yaml
├── predict.py
├── requirements.txt
└── README.md
```

---

## Setup

### Mac / Linux

```bash
cd soil-nutrients-v1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows

```cmd
cd soil-nutrients-v1
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## How to Run

### 1. Place your data file

Copy your CSV or Excel file into `data/raw/`. The file must contain:
- **Spectral columns** — pattern like `a(700nm)`, `G(560nm)`, `J(705nmn)` (any letter prefix, wavelength number, with or without `nm`/`NM`/`Nm` suffix — all normalised automatically)
- **Nutrient columns** — named: `n`, `p2o5`, `k`, `oc`, `ca`, `mg`, `s`, `fe`, `mn`, `zn`, `cu`, `b` (or common variants)

### 2. Edit `predict.py` (top of file only)

```python
TRAINING_FILE = "data/raw/your_training_file.csv"   # ← your file
INPUT_FILE    = "data/raw/your_training_file.csv"   # ← file to predict on
```

### 3. Run

**Mac/Linux:**
```bash
python3 predict.py
```

**Windows:**
```cmd
python predict.py
```

### 4. Outputs

| Output | Location |
|--------|----------|
| Predictions CSV | `reports/predictions.csv` |
| Model pipelines | `models/saved_models/{nutrient}_pipeline.joblib` |
| All figures | `reports/figures/` |

---

## EDA Notebook

```bash
# Mac/Linux
jupyter notebook notebooks/01_eda_and_exploration.ipynb

# Windows
jupyter notebook notebooks\01_eda_and_exploration.ipynb
```

The notebook runs out of the box with **synthetic data** if no real file is present. Place your file at the path in `config.yaml` and re-run to use real data.

---

## Column Name Normalisation

The system automatically fixes common column name issues:

| Raw column | Normalised |
|------------|-----------|
| `G(560NM)` | `g(560nm)` |
| `J(705nmn)` | `j(705nm)` |
| `A(700)` | `a(700nm)` |
| `  B( 860Nm )` | `b(860nm)` |

Any single letter before the bracket (a–z, A–Z) is accepted. The wavelength number must be numeric. The unit suffix (`nm`, `NM`, `Nm`, `nM`, `nmn`) or its complete absence — all handled.

---

## Nutrient Range Classification

Each predicted value is classified as LOW / MEDIUM / HIGH with advice:

| Range | Condition | Advice (example: N) |
|-------|-----------|---------------------|
| LOW   | < low threshold | Apply full fertiliser dose urgently |
| MEDIUM | low ≤ value < high | Apply normal fertiliser dose |
| HIGH  | ≥ high threshold | Reduce or skip fertiliser — soil is rich |

Thresholds and advice strings for all 12 nutrients are defined in `configs/config.yaml`.

---

## Changing the Training File

1. Copy your new file to `data/raw/`
2. Update `TRAINING_FILE` at the top of `predict.py`
3. Re-run `python3 predict.py`

Saved models are overwritten automatically.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `FileNotFoundError: Training file not found` | Check `TRAINING_FILE` path; ensure you are in `soil-nutrients-v1/` |
| `No spectral columns found` | Check column names match pattern `x(NNNnm)`; try running on a sample row first |
| `No nutrient columns found` | Rename nutrient columns to `n`, `p2o5`, `k`, etc. |
| Low R² (below 0.70) | Check for outliers, verify spectral columns are correct, collect more samples |
| `Prediction std collapse` warning | Nutrient may have very low variance in your dataset; check raw data distribution |
| LightGBM install fails on ARM Mac | Use `pip install lightgbm --no-binary lightgbm` |
| XGBoost slow on Windows | Ensure you have OpenMP installed; or set `n_jobs=1` in `models.py` |
| Notebook won't start | Ensure `ipykernel` is installed: `pip install ipykernel notebook` |

---

## Preprocessing Pipeline

Applied in this fixed order:

1. **SNV (Standard Normal Variate)** — row-wise scatter correction
2. **Savitzky-Golay 1st derivative** — window=5, polyorder=2 — sharpens peaks
3. **StandardScaler** — zero mean, unit variance per feature

No PCA. All 21 spectral bands are used directly.

---

## Milestone 2 (Not Yet Built)

Milestone 2 will cover Raspberry Pi deployment: model selection for ARM, memory optimisation for 12 simultaneous models, and on-device prediction. Will be built after Milestone 1 is confirmed working with real data.
