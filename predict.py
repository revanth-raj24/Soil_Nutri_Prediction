"""
predict.py — Generate soil nutrient predictions using saved trained pipelines.

USAGE:
  1. Run train.py first to train and save models.
  2. Set INPUT_FILE to the file you want predictions for (spectral columns only,
     or spectral + nutrient columns for evaluation mode).
  3. Run: python3 predict.py

The script will:
  - Load saved pipeline for each nutrient from models/saved_models/
  - Predict all available nutrients on INPUT_FILE
  - Classify each prediction as LOW / MEDIUM / HIGH with agronomic advice
  - Save results to reports/predictions.csv
"""

import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

# ─── USER SETTINGS ───────────────────────────────────────────────────────────
INPUT_FILE = "data/raw/input with Bidar,UP,kar,TN,kerala,guj-17-3-2026 -test.xlsx"   # ← change to prediction target
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd

from src.data_loader import load_config, load_data, detect_spectral_columns, detect_nutrient_columns
from train           import load_pipeline


# ---------------------------------------------------------------------------
# Nutrient range classification
# ---------------------------------------------------------------------------

def _get_nutrient_thresholds(cfg: dict) -> dict:
    """Build {nutrient: {low, high, low_advice, medium_advice, high_advice}}."""
    thresholds = {}
    for item in cfg["data"]["nutrients"]:
        thresholds[item["name"]] = {
            "low":           item["low"],
            "high":          item["high"],
            "low_advice":    item.get("low_advice",    "Below optimal range"),
            "medium_advice": item.get("medium_advice", "Within optimal range"),
            "high_advice":   item.get("high_advice",   "Above optimal range"),
        }
    return thresholds


def classify_value(value: float, thresholds: dict) -> tuple[str, str]:
    """Return (range_label, advice_string) for a single predicted value."""
    if value < thresholds["low"]:
        return "LOW", thresholds["low_advice"]
    elif value >= thresholds["high"]:
        return "HIGH", thresholds["high_advice"]
    return "MEDIUM", thresholds["medium_advice"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    print("\n" + "=" * 70)
    print("  SOIL NUTRIENT PREDICTION — Inference")
    print("=" * 70)

    # ── Load config ──────────────────────────────────────────────────────────
    cfg = load_config("configs/config.yaml")
    max_samp       = cfg["data"]["max_samples"]
    models_dir     = cfg["paths"]["models_dir"]
    nutrient_names = [n["name"] for n in cfg["data"]["nutrients"]]
    thresholds     = _get_nutrient_thresholds(cfg)

    # ── Discover which nutrients have saved pipelines ────────────────────────
    saved_nutrients = [
        n for n in nutrient_names
        if (Path(models_dir) / f"{n}_pipeline.joblib").exists()
    ]

    if not saved_nutrients:
        print(
            f"\n[ERROR] No trained pipelines found in '{models_dir}'.\n"
            "Please run train.py first to train and save models."
        )
        sys.exit(1)

    print(f"\n  Found {len(saved_nutrients)} saved pipeline(s): {saved_nutrients}")

    # ── Load input file ──────────────────────────────────────────────────────
    print(f"\n[1/3] Loading input data from '{INPUT_FILE}'...")
    df_input = load_data(INPUT_FILE, max_samples=max_samp)

    # Detect spectral columns in input; we need the training-time column order
    # from any one pipeline to align correctly.
    print(f"\n[2/3] Loading saved pipelines from '{models_dir}/'...")
    pipelines = {}
    for nutrient in saved_nutrients:
        try:
            pipelines[nutrient] = load_pipeline(nutrient, models_dir)
        except FileNotFoundError as exc:
            print(f"  [SKIP] {exc}")

    if not pipelines:
        print("\n[ERROR] Failed to load any pipelines. Re-run train.py.")
        sys.exit(1)

    # ── Align spectral columns to training order ─────────────────────────────
    # The preprocessing pipeline inside joblib knows the expected feature count.
    # We infer the training spectral columns from detect_spectral_columns on the
    # input file (same instrument → same bands), then apply the stored scaler.
    input_spectral = detect_spectral_columns(df_input)

    if not input_spectral:
        print(
            "\n[ERROR] No spectral columns found in input file.\n"
            "Expected pattern: x(NNNnm) e.g. a(700nm)\n"
            "Please check your column names and re-run."
        )
        sys.exit(1)

    X_input = df_input[input_spectral].values

    # Check if actual nutrient values are present (evaluation mode)
    input_nutrient_map = detect_nutrient_columns(df_input, nutrient_names)
    has_actuals = len(input_nutrient_map) > 0

    # ── Build output dataframe ───────────────────────────────────────────────
    print(f"\n[3/3] Predicting on {len(df_input):,} samples...")

    n_input = len(df_input)
    nutrient_spectral_set = set(input_spectral)
    passthrough_cols = [
        c for c in df_input.columns
        if (c not in nutrient_spectral_set) and (c not in set(input_nutrient_map.values()))
    ]
    out_df = pd.DataFrame({"sample_number": range(1, n_input + 1)})
    if passthrough_cols:
        out_df = pd.concat([out_df, df_input[passthrough_cols].reset_index(drop=True)], axis=1)

    print(f"\n  {'Nutrient':<10} {'Std':>8} {'Mean':>9} {'Std<5%rng':>10}", end="")
    if has_actuals:
        print(f"  {'R²':>7} {'RMSE':>8}", end="")
    print()
    print(f"  {'-'*10} {'-'*8} {'-'*9} {'-'*10}", end="")
    if has_actuals:
        print(f"  {'-'*7} {'-'*8}", end="")
    print()

    for nutrient, pipeline_dict in pipelines.items():
        X_proc = pipeline_dict["preprocessing"].transform(X_input)
        preds  = pipeline_dict["model"].predict(X_proc)

        pred_std  = float(np.std(preds))
        pred_mean = float(np.mean(preds))
        val_range = float(np.max(preds) - np.min(preds)) if len(preds) > 1 else 1.0
        collapse  = val_range > 0 and (pred_std / val_range) < 0.05

        out_df[f"predicted_{nutrient}"] = preds

        t = thresholds.get(nutrient, {"low": 0, "high": 9999,
                                       "low_advice": "", "medium_advice": "", "high_advice": ""})
        ranges, advices = [], []
        for v in preds:
            rng, adv = classify_value(v, t)
            ranges.append(rng)
            advices.append(adv)

        out_df[f"range_{nutrient}"]  = ranges
        out_df[f"advice_{nutrient}"] = advices

        collapse_flag = " ⚠️" if collapse else "  "
        print(f"  {nutrient.upper():<10} {pred_std:>8.3f} {pred_mean:>9.3f} {collapse_flag:>10}", end="")

        if has_actuals and nutrient in input_nutrient_map:
            actual_col = input_nutrient_map[nutrient]
            y_actual   = df_input[actual_col].values
            from sklearn.metrics import r2_score, mean_squared_error
            r2   = r2_score(y_actual, preds)
            rmse = float(np.sqrt(mean_squared_error(y_actual, preds)))
            out_df[f"actual_{nutrient}"] = y_actual
            out_df[f"error_{nutrient}"]  = y_actual - preds
            print(f"  {r2:>7.4f} {rmse:>8.3f}", end="")
        print()

    # ── Save predictions CSV ─────────────────────────────────────────────────
    Path("reports").mkdir(parents=True, exist_ok=True)
    pred_path = "reports/predictions.csv"
    out_df.to_csv(pred_path, index=False)
    print(f"\n  💾 Predictions saved → {pred_path}")

    total_time = time.perf_counter() - t_start
    mins = int(total_time // 60)
    secs = total_time % 60
    print(f"\n  ⏱️  Total run time: {mins}m {secs:.0f}s")
    print("\n" + "=" * 70)
    print("  Done. Check reports/predictions.csv")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
