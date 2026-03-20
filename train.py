"""
train.py — Train and save soil nutrient prediction models.

USAGE:
  1. Set TRAINING_FILE to your labelled CSV/Excel with spectral + nutrient columns.
  2. Run: python3 train.py

The script will:
  - Train 3 models per nutrient, print leaderboard, auto-select best
  - Save fitted pipelines to models/saved_models/{nutrient}_pipeline.joblib
  - Save training figures to reports/figures/
"""

import sys
import time
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.data_loader   import load_config, load_data, detect_spectral_columns, detect_nutrient_columns
from src.models        import get_models, get_feature_importances
from src.preprocessing import fit_transform_spectral
from src.gpu_utils     import get_gpu_config, log_gpu_status
from src.visualise     import save_all_figures

# ─── USER SETTINGS ───────────────────────────────────────────────────────────
TRAINING_FILE = "data/raw/input with Bidar,UP,kar,TN,kerala,guj-17-3-2026train.xlsx"   # ← change to your labelled file
# ─────────────────────────────────────────────────────────────────────────────


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins}m {secs:.0f}s"


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ---------------------------------------------------------------------------
# Per-nutrient training
# ---------------------------------------------------------------------------

def train_nutrient(
    nutrient: str,
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    cfg: dict,
) -> dict:
    """
    Train all 3 models for one nutrient. Returns result dict with:
      - leaderboard rows
      - best_model_name
      - best_model (fitted estimator)
      - best_pipeline (preprocessing pipeline fitted on train)
      - best_test_r2, best_test_rmse, best_test_mae
      - feature_importances (top features)
      - training_times {model_name: seconds}
    """
    eval_cfg = cfg.get("evaluation", {})
    cv_folds = eval_cfg.get("cv_folds", 5)
    r2_min   = eval_cfg.get("target_r2_min", 0.70)
    r2_ideal = eval_cfg.get("target_r2_ideal", 0.75)
    seed     = cfg.get("project", {}).get("random_seed", 42)

    # Drop rows where the target nutrient label is NaN (affects some nutrients
    # like ZN whose column is sparsely populated in the raw data).
    train_valid = ~np.isnan(y_train)
    test_valid  = ~np.isnan(y_test)
    n_train_dropped = int(np.sum(~train_valid))
    n_test_dropped  = int(np.sum(~test_valid))
    if n_train_dropped or n_test_dropped:
        print(
            f"  [INFO] '{nutrient}': dropped {n_train_dropped} train row(s) and "
            f"{n_test_dropped} test row(s) with NaN labels."
        )
    X_train_raw = X_train_raw[train_valid]
    y_train     = y_train[train_valid]
    X_test_raw  = X_test_raw[test_valid]
    y_test      = y_test[test_valid]

    if len(y_train) == 0:
        raise RuntimeError(
            f"No valid (non-NaN) training samples for nutrient '{nutrient}'."
        )

    gpu_config = get_gpu_config(cfg)

    X_train_proc, X_test_proc, prep_pipeline = fit_transform_spectral(
        X_train_raw, X_test_raw, cfg
    )

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    models = get_models(random_seed=seed, gpu_config=gpu_config)

    # n_jobs=1 for CV when GPU models are active — multiple worker processes
    # would each try to acquire the same CUDA context and deadlock/crash.
    cv_n_jobs = gpu_config.get("cv_n_jobs", -1)

    leaderboard = []
    training_times: dict[str, float] = {}

    for model_name, model in models.items():
        try:
            t0_cv = time.perf_counter()
            cv_scores = cross_val_score(
                model, X_train_proc, y_train,
                cv=kf, scoring="r2", n_jobs=cv_n_jobs
            )
            cv_time = time.perf_counter() - t0_cv

            cv_r2  = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))

            t0_fit = time.perf_counter()
            model.fit(X_train_proc, y_train)
            fit_time = time.perf_counter() - t0_fit

            total_time = cv_time + fit_time
            training_times[model_name] = total_time

            y_pred    = model.predict(X_test_proc)
            test_r2   = float(r2_score(y_test, y_pred))
            test_rmse = _rmse(y_test, y_pred)
            test_mae  = float(mean_absolute_error(y_test, y_pred))

            leaderboard.append({
                "model":      model_name,
                "cv_r2":      cv_r2,
                "cv_std":     cv_std,
                "test_r2":    test_r2,
                "test_rmse":  test_rmse,
                "test_mae":   test_mae,
                "train_time": total_time,
                "_model_obj": model,
            })

        except Exception as exc:
            print(f"    [ERROR] {model_name} failed for '{nutrient}': {exc}")
            training_times[model_name] = 0.0

    if not leaderboard:
        raise RuntimeError(f"All models failed for nutrient '{nutrient}'.")

    leaderboard.sort(key=lambda r: r["test_r2"], reverse=True)
    best = leaderboard[0]

    print(f"\n  {'Model':<14} {'CV R²':>7} {'CV±':>6} {'Test R²':>8} {'RMSE':>9} {'MAE':>9} {'Train Time':>11}")
    print(f"  {'-'*14} {'-'*7} {'-'*6} {'-'*8} {'-'*9} {'-'*9} {'-'*11}")
    for row in leaderboard:
        marker = " ◀ BEST" if row["model"] == best["model"] else ""
        print(
            f"  {row['model']:<14} "
            f"{row['cv_r2']:>7.4f} "
            f"{row['cv_std']:>6.4f} "
            f"{row['test_r2']:>8.4f} "
            f"{row['test_rmse']:>9.4f} "
            f"{row['test_mae']:>9.4f} "
            f"{_fmt_time(row['train_time']):>11}"
            f"{marker}"
        )

    if best["test_r2"] < r2_min:
        print(
            f"\n  ⚠️  WARNING: Best Test R² = {best['test_r2']:.4f} is below target {r2_min}.\n"
            "  Suggestions:\n"
            "    • Check for outliers or data quality issues\n"
            "    • Verify spectral column detection is correct\n"
            "    • Try collecting more training samples\n"
            "    • Consider tuning hyperparameters in src/models.py"
        )
    elif best["test_r2"] < r2_ideal:
        print(
            f"\n  ℹ️  Note: Test R² = {best['test_r2']:.4f} meets minimum but is below ideal {r2_ideal}."
        )

    importances = get_feature_importances(best["_model_obj"], feature_names)

    best_model_obj = best["_model_obj"]
    y_pred_all = best_model_obj.predict(X_test_proc)
    pred_std   = float(np.std(y_pred_all))
    val_range  = float(np.max(y_test) - np.min(y_test)) if len(y_test) > 0 else 1.0
    if val_range > 0 and (pred_std / val_range) < 0.05:
        print(
            f"\n  ⚠️  WARNING: Prediction std ({pred_std:.4f}) < 5% of value range ({val_range:.4f}).\n"
            "  Predictions may be collapsing toward the mean. Possible causes:\n"
            "    • Insufficient training data\n"
            "    • Nutrient column has very low variance\n"
            "    • Spectral features are not correlated with this nutrient\n"
            "    • Try increasing n_estimators or reducing regularisation"
        )

    return {
        "leaderboard":         leaderboard,
        "best_model_name":     best["model"],
        "best_model":          best["_model_obj"],
        "best_pipeline":       prep_pipeline,
        "best_test_r2":        best["test_r2"],
        "best_test_rmse":      best["test_rmse"],
        "best_test_mae":       best["test_mae"],
        "feature_importances": importances,
        "training_times":      training_times,
        "X_test_proc":         X_test_proc,
        "y_pred_test":         y_pred_all,
    }


# ---------------------------------------------------------------------------
# Pipeline save / load  (used by predict.py)
# ---------------------------------------------------------------------------

def save_pipeline(
    nutrient: str,
    preprocessing_pipeline,
    model,
    models_dir: str = "models/saved_models",
) -> str:
    """Save {preprocessing_pipeline, model} as a single dict to joblib. Returns path."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{nutrient}_pipeline.joblib"
    joblib.dump({"preprocessing": preprocessing_pipeline, "model": model}, out_path)
    return str(out_path)


def load_pipeline(nutrient: str, models_dir: str = "models/saved_models") -> dict:
    """Load saved pipeline dict for a nutrient."""
    path = Path(models_dir) / f"{nutrient}_pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved pipeline found at '{path}'.")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Full training run
# ---------------------------------------------------------------------------

def run_training(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_dict_train: dict,
    y_dict_test: dict,
    feature_names: list[str],
    cfg: dict,
) -> dict:
    """
    Train all models for all available nutrients.
    Returns dict of {nutrient: result_dict}.
    Catches per-nutrient exceptions and continues.
    """
    results = {}
    nutrients = list(y_dict_train.keys())
    total_nutrients = len(nutrients)

    print(f"\n{'='*65}")
    print(f"  TRAINING  —  {total_nutrients} nutrient(s)  ×  3 models  ×  5-fold CV")
    print(f"{'='*65}")
    log_gpu_status(get_gpu_config(cfg))

    for idx, nutrient in enumerate(nutrients, 1):
        print(f"\n[{idx}/{total_nutrients}] ── Nutrient: {nutrient.upper()} ──")
        try:
            result = train_nutrient(
                nutrient=nutrient,
                X_train_raw=X_train_raw,
                X_test_raw=X_test_raw,
                y_train=y_dict_train[nutrient],
                y_test=y_dict_test[nutrient],
                feature_names=feature_names,
                cfg=cfg,
            )
            results[nutrient] = result

            saved_path = save_pipeline(
                nutrient=nutrient,
                preprocessing_pipeline=result["best_pipeline"],
                model=result["best_model"],
                models_dir=cfg["paths"]["models_dir"],
            )
            print(f"\n  ✅ Best model: {result['best_model_name']}  |  Test R²: {result['best_test_r2']:.4f}")
            print(f"  💾 Pipeline saved → {saved_path}")

            top5 = result["feature_importances"][:5]
            print(f"  🔬 Top-5 spectral bands: {', '.join(f[0] for f in top5)}")

        except Exception as exc:
            print(f"\n  [ERROR] Training failed for '{nutrient}': {exc}")

    print(f"\n{'='*65}")
    print(f"  Training complete. {len(results)}/{total_nutrients} nutrients trained successfully.")
    print(f"{'='*65}\n")

    return results


# ---------------------------------------------------------------------------
# Summary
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
# Entry point
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    print("\n" + "=" * 70)
    print("  SOIL NUTRIENT PREDICTION — Model Training")
    print("=" * 70)

    cfg = load_config("configs/config.yaml")
    seed        = cfg["project"]["random_seed"]
    test_size   = cfg["data"]["test_size"]
    max_samp    = cfg["data"]["max_samples"]
    figures_dir = cfg["paths"]["figures_dir"]

    nutrient_names = [n["name"] for n in cfg["data"]["nutrients"]]

    print(f"\n[1/4] Loading training data from '{TRAINING_FILE}'...")
    df_train = load_data(TRAINING_FILE, max_samples=max_samp)

    spectral_cols    = detect_spectral_columns(df_train)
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

    print(f"\n[2/4] Splitting data  ({int((1-test_size)*100)}/{int(test_size*100)} train/test)...")
    X = df_train[spectral_cols].values

    y_dict = {
        nutrient: df_train[col].values
        for nutrient, col in nutrient_col_map.items()
    }

    all_idx = np.arange(len(df_train))
    train_idx, test_idx = train_test_split(all_idx, test_size=test_size, random_state=seed)

    X_train_raw = X[train_idx]
    X_test_raw  = X[test_idx]

    y_train_dict = {nut: y[train_idx] for nut, y in y_dict.items()}
    y_test_dict  = {nut: y[test_idx]  for nut, y in y_dict.items()}

    print(f"  Train: {len(train_idx):,} rows  |  Test: {len(test_idx):,} rows")

    print(f"\n[3/4] Training models...")
    results = run_training(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        y_dict_train=y_train_dict,
        y_dict_test=y_test_dict,
        feature_names=spectral_cols,
        cfg=cfg,
    )

    print_summary(results, cfg)

    print(f"\n[4/4] Saving figures to '{figures_dir}/'...")
    save_all_figures(
        df=df_train,
        spectral_cols=spectral_cols,
        nutrient_col_map=nutrient_col_map,
        results=results,
        y_test_dict=y_test_dict,
        figures_dir=figures_dir,
    )

    total_time = time.perf_counter() - t_start
    mins = int(total_time // 60)
    secs = total_time % 60
    print(f"\n  ⏱️  Total training time: {mins}m {secs:.0f}s")
    print("\n" + "=" * 70)
    print("  Done. Pipelines saved to models/saved_models/")
    print("  Run predict.py to generate predictions on new data.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
