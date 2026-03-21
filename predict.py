"""
predict.py — Predict Soil Nutrients using pre-trained ML System models.

USAGE:
  1. Set INPUT_FILE to the file you want predictions for.
  2. Run: python3 predict.py

The script will:
  - Predict all 12 nutrients on INPUT_FILE using previously trained models.
  - Classify each prediction as LOW / MEDIUM / HIGH with agronomic advice.
  - Save results to reports/predictions.csv.
"""

import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd

# ─── USER SETTINGS ───────────────────────────────────────────────────────────
INPUT_FILE    = "data/raw/input with Bidar,UP,kar,TN,kerala,guj-17-3-2026 -test.xlsx"   # ← change to prediction target
# ─────────────────────────────────────────────────────────────────────────────

from src.data_loader import load_config, load_data, detect_spectral_columns, detect_nutrient_columns
from src.train       import load_pipeline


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
# Prediction with a saved pipeline
# ---------------------------------------------------------------------------

def predict_with_pipeline(pipeline_dict: dict, X_raw: np.ndarray) -> np.ndarray:
    """Apply stored preprocessing then predict."""
    X_proc = pipeline_dict["preprocessing"].transform(X_raw)
    return pipeline_dict["model"].predict(X_proc)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    print("\n" + "=" * 70)
    print("  SOIL NUTRIENT PREDICTION — Prediction Mode")
    print("=" * 70)

    # ── Load config ──────────────────────────────────────────────────────────
    cfg = load_config("configs/config.yaml")
    max_samp   = cfg["data"]["max_samples"]
    models_dir  = cfg["paths"]["models_dir"]

    nutrient_names = [n["name"] for n in cfg["data"]["nutrients"]]
    thresholds     = _get_nutrient_thresholds(cfg)

    # ── Predict on INPUT_FILE ────────────────────────────────────────────────
    print(f"\n[1/1] Predicting on INPUT_FILE: '{INPUT_FILE}'...")
    df_input = load_data(INPUT_FILE, max_samples=max_samp)
    df_input_norm, _ = df_input, None  # already normalised by load_data

    # Detect spectral cols in input file
    input_spectral = detect_spectral_columns(df_input)

    if not input_spectral:
        print(
            "\n[ERROR] No spectral columns found after normalisation.\n"
            "Expected pattern: x(NNNnm) e.g. a(700nm), G(560nm), J(705nmn)\n"
            "Please check your column names and re-run."
        )
        sys.exit(1)

    X_input = df_input[input_spectral].values

    # Check if actual values present in input file
    input_nutrient_map = detect_nutrient_columns(df_input, nutrient_names)
    has_actuals = len(input_nutrient_map) > 0

    # Build predictions dataframe
    n_input = len(df_input)
    # Retain non-spectral, non-nutrient metadata columns (e.g. "state" name)
    passthrough_cols = [
        c for c in df_input.columns
        if (c not in input_spectral) and (c not in set(input_nutrient_map.values()))
    ]
    out_df = pd.DataFrame({"sample_number": range(1, n_input + 1)})
    if passthrough_cols:
        out_df = pd.concat([out_df, df_input[passthrough_cols].reset_index(drop=True)], axis=1)

    print(f"\n  Predictions for {n_input:,} samples:")
    print(f"  {'Nutrient':<10} {'Std':>8} {'Mean':>9} {'Std<5%rng':>10}", end="")
    if has_actuals:
        print(f"  {'R²':>7} {'RMSE':>8}", end="")
    print()
    print(f"  {'-'*10} {'-'*8} {'-'*9} {'-'*10}", end="")
    if has_actuals:
        print(f"  {'-'*7} {'-'*8}", end="")
    print()

    for nutrient in nutrient_names:
        try:
            pipeline_dict = load_pipeline(nutrient, models_dir=models_dir)
        except Exception as e:
            print(f"  {nutrient.upper():<10} [Model not found: {e}]")
            continue

        try:
            preds = predict_with_pipeline(pipeline_dict, X_input)
        except Exception as e:
            print(f"  {nutrient.upper():<10} [Prediction failed: {e}]")
            continue

        pred_std   = float(np.std(preds))
        pred_mean  = float(np.mean(preds))
        val_range  = float(np.max(preds) - np.min(preds)) if len(preds) > 1 else 1.0
        collapse   = val_range > 0 and (pred_std / val_range) < 0.05

        out_df[f"predicted_{nutrient}"] = preds

        # Range + advice
        ranges  = []
        advices = []
        t = thresholds.get(nutrient, {"low": 0, "high": 9999,
                                       "low_advice": "", "medium_advice": "", "high_advice": ""})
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
            y_actual = df_input[actual_col].values
            from sklearn.metrics import r2_score, mean_squared_error
            r2   = r2_score(y_actual, preds)
            rmse = float(np.sqrt(mean_squared_error(y_actual, preds)))
            out_df[f"actual_{nutrient}"] = y_actual
            out_df[f"error_{nutrient}"]  = y_actual - preds
            print(f"  {r2:>7.4f} {rmse:>8.3f}", end="")
        print()

    # Save predictions CSV
    Path("reports").mkdir(parents=True, exist_ok=True)
    pred_path = "reports/predictions.csv"
    out_df.to_csv(pred_path, index=False)
    print(f"\n  💾 Predictions saved → {pred_path}")

    # ── Total time ───────────────────────────────────────────────────────────
    total_time = time.perf_counter() - t_start
    mins = int(total_time // 60)
    secs = total_time % 60
    print(f"\n  ⏱️  Total run time: {mins}m {secs:.0f}s")
    print("\n" + "=" * 70)
    print("  Done. Check reports/predictions.csv")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
