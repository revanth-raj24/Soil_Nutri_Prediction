"""
predict.py — Main entry point for Soil Nutrient Prediction ML System.

USAGE:
  1. Set TRAINING_FILE to your labelled CSV/Excel with spectral + nutrient columns.
  2. Set INPUT_FILE  to the file you want predictions for (can be same as TRAINING_FILE
     for evaluation mode, or a new file with spectral columns only for predict-only mode).
  3. Run: python3 predict.py

The script will:
  - Train 3 models per nutrient, print leaderboard, auto-select best
  - Predict all 12 nutrients on INPUT_FILE
  - Classify each prediction as LOW / MEDIUM / HIGH with agronomic advice
  - Save results to reports/predictions.csv
"""

import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

# ─── USER SETTINGS ───────────────────────────────────────────────────────────
TRAINING_FILE = "data/raw/input with Bidar,UP,kar,TN,kerala,guj-17-3-2026train.xlsx"   # ← change to your file
INPUT_FILE    = "data/raw/input with Bidar,UP,kar,TN,kerala,guj-17-3-2026 -test.xlsx"   # ← change to prediction target
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader    import load_config, load_data, detect_spectral_columns, detect_nutrient_columns
from src.train          import run_training
from src.visualise      import save_all_figures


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
# Summary printing
# ---------------------------------------------------------------------------

def print_summary(results: dict, cfg: dict):
    """Print per-nutrient summary table after training."""
    r2_min = cfg["evaluation"]["target_r2_min"]
    print("\n" + "=" * 70)
    print(f"  {'Nutrient':<10} {'Best Model':<14} {'Test R²':>8} {'RMSE':>9} {'MAE':>9}")
    print(f"  {'-'*10} {'-'*14} {'-'*8} {'-'*9} {'-'*9}")
    for nutrient, res in results.items():
        flag = "" if res["best_test_r2"] >= r2_min else "  ⚠️"
        print(
            f"  {nutrient.upper():<10} "
            f"{res['best_model_name']:<14} "
            f"{res['best_test_r2']:>8.4f} "
            f"{res['best_test_rmse']:>9.4f} "
            f"{res['best_test_mae']:>9.4f}"
            f"{flag}"
        )
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    print("\n" + "=" * 70)
    print("  SOIL NUTRIENT PREDICTION — Milestone 1")
    print("=" * 70)

    # ── Load config ──────────────────────────────────────────────────────────
    cfg = load_config("configs/config.yaml")
    seed       = cfg["project"]["random_seed"]
    test_size  = cfg["data"]["test_size"]
    max_samp   = cfg["data"]["max_samples"]
    figures_dir = cfg["paths"]["figures_dir"]
    models_dir  = cfg["paths"]["models_dir"]

    nutrient_names = [n["name"] for n in cfg["data"]["nutrients"]]
    thresholds     = _get_nutrient_thresholds(cfg)

    # ── Load training data ───────────────────────────────────────────────────
    print(f"\n[1/5] Loading training data from '{TRAINING_FILE}'...")
    df_train = load_data(TRAINING_FILE, max_samples=max_samp)

    spectral_cols   = detect_spectral_columns(df_train)
    nutrient_col_map = detect_nutrient_columns(df_train, nutrient_names)

    if not spectral_cols:
        print(
            "\n[ERROR] No spectral columns found after normalisation.\n"
            "Expected pattern: x(NNNnm) e.g. a(700nm), G(560nm), J(705nmn)\n"
            "Please check your column names and re-run."
        )
        sys.exit(1)

    if not nutrient_col_map:
        print(
            "\n[ERROR] No nutrient columns found in training data.\n"
            "Expected names like: n, p2o5, k, oc, ca, mg, s, fe, mn, zn, cu, b\n"
            "Please verify column names in your file."
        )
        sys.exit(1)

    print(f"\n  ✅ Spectral columns detected ({len(spectral_cols)}): {spectral_cols}")
    print(f"  ✅ Nutrient columns detected ({len(nutrient_col_map)}): {list(nutrient_col_map.keys())}")

    # ── Train/test split ─────────────────────────────────────────────────────
    print(f"\n[2/5] Splitting data  ({int((1-test_size)*100)}/{int(test_size*100)} train/test)...")
    X = df_train[spectral_cols].values

    y_dict = {
        nutrient: df_train[col].values
        for nutrient, col in nutrient_col_map.items()
    }

    # Split on row indices so all nutrients share the same split
    n_total = len(df_train)
    all_idx = np.arange(n_total)
    train_idx, test_idx = train_test_split(all_idx, test_size=test_size, random_state=seed)

    X_train_raw = X[train_idx]
    X_test_raw  = X[test_idx]

    y_train_dict = {nut: y[train_idx] for nut, y in y_dict.items()}
    y_test_dict  = {nut: y[test_idx]  for nut, y in y_dict.items()}

    print(f"  Train: {len(train_idx):,} rows  |  Test: {len(test_idx):,} rows")

    # ── Train all models ─────────────────────────────────────────────────────
    print(f"\n[3/5] Training models...")
    results = run_training(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        y_dict_train=y_train_dict,
        y_dict_test=y_test_dict,
        feature_names=spectral_cols,
        cfg=cfg,
    )

    print_summary(results, cfg)

    # ── Save figures ─────────────────────────────────────────────────────────
    print(f"\n[4/5] Saving figures to '{figures_dir}/'...")
    save_all_figures(
        df=df_train,
        spectral_cols=spectral_cols,
        nutrient_col_map=nutrient_col_map,
        results=results,
        y_test_dict=y_test_dict,
        figures_dir=figures_dir,
    )

    # ── Predict on INPUT_FILE ────────────────────────────────────────────────
    print(f"\n[5/5] Predicting on INPUT_FILE: '{INPUT_FILE}'...")
    df_input = load_data(INPUT_FILE, max_samples=max_samp)
    df_input_norm, _ = df_input, None  # already normalised by load_data

    # Detect spectral cols in input file
    input_spectral = detect_spectral_columns(df_input)
    missing_bands  = set(spectral_cols) - set(input_spectral)
    if missing_bands:
        print(
            f"\n  [WARNING] Input file is missing {len(missing_bands)} spectral band(s): "
            f"{sorted(missing_bands)}\n"
            "  Predictions will use only available bands — accuracy may be reduced."
        )

    # Align columns
    available_bands = [c for c in spectral_cols if c in df_input.columns]
    X_input = df_input[available_bands].values

    # If some bands missing, pad with zeros
    if len(available_bands) < len(spectral_cols):
        X_full = np.zeros((len(X_input), len(spectral_cols)))
        for i, band in enumerate(spectral_cols):
            if band in df_input.columns:
                j = spectral_cols.index(band)
                X_full[:, j] = df_input[band].values
        X_input = X_full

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

    for nutrient, res in results.items():
        pipeline_dict = {
            "preprocessing": res["best_pipeline"],
            "model":         res["best_model"],
        }
        preds = predict_with_pipeline(pipeline_dict, X_input)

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
    print("  Done. Check reports/predictions.csv and reports/figures/")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
