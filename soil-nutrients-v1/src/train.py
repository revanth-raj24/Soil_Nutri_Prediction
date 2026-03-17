"""
train.py
Cross-validated training, leaderboard printing, best-model selection,
and pipeline saving. Training time is recorded per model per nutrient.

GPU note: when any GPU model is active, cross_val_score uses n_jobs=1 to
prevent multiple worker processes from fighting over the same CUDA context.
"""

import time
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.models import get_models, get_feature_importances
from src.preprocessing import fit_transform_spectral
from src.gpu_utils import get_gpu_config, log_gpu_status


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


def _classify_nutrient(value: float, low: float, high: float) -> str:
    """Return LOW / MEDIUM / HIGH classification string."""
    if value < low:
        return "LOW"
    elif value >= high:
        return "HIGH"
    return "MEDIUM"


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

    # Resolve GPU config once per nutrient call (cheap; cached by hardware probe)
    gpu_config = get_gpu_config(cfg)

    # Fit preprocessing once per nutrient (shared across models)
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
            # ----- Cross-validation -----
            t0_cv = time.perf_counter()
            cv_scores = cross_val_score(
                model, X_train_proc, y_train,
                cv=kf, scoring="r2", n_jobs=cv_n_jobs
            )
            cv_time = time.perf_counter() - t0_cv

            cv_r2  = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))

            # ----- Final fit on full train set -----
            t0_fit = time.perf_counter()
            model.fit(X_train_proc, y_train)
            fit_time = time.perf_counter() - t0_fit

            total_time = cv_time + fit_time
            training_times[model_name] = total_time

            # ----- Test evaluation -----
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

    # Sort by Test R² descending
    leaderboard.sort(key=lambda r: r["test_r2"], reverse=True)
    best = leaderboard[0]

    # ----- Print leaderboard -----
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

    # ----- Warnings -----
    if best["test_r2"] < r2_min:
        print(
            f"\n  ⚠️  WARNING: Best Test R² = {best['test_r2']:.4f} is below target {r2_min}.\n"
            "  Suggestions:\n"
            "    • Check for outliers or data quality issues\n"
            "    • Verify spectral column detection is correct\n"
            "    • Try collecting more training samples\n"
            "    • Consider tuning hyperparameters in models.py"
        )
    elif best["test_r2"] < r2_ideal:
        print(
            f"\n  ℹ️  Note: Test R² = {best['test_r2']:.4f} meets minimum but is below ideal {r2_ideal}."
        )

    # ----- Feature importances -----
    importances = get_feature_importances(best["_model_obj"], feature_names)

    # ----- Std collapse check -----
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
        "leaderboard":       leaderboard,
        "best_model_name":   best["model"],
        "best_model":        best["_model_obj"],
        "best_pipeline":     prep_pipeline,
        "best_test_r2":      best["test_r2"],
        "best_test_rmse":    best["test_rmse"],
        "best_test_mae":     best["test_mae"],
        "feature_importances": importances,
        "training_times":    training_times,
        "X_test_proc":       X_test_proc,
        "y_pred_test":       y_pred_all,
    }


# ---------------------------------------------------------------------------
# Pipeline saving
# ---------------------------------------------------------------------------

def save_pipeline(
    nutrient: str,
    preprocessing_pipeline,
    model,
    models_dir: str = "models/saved_models",
) -> str:
    """
    Save {preprocessing_pipeline, model} as a single dict to joblib.
    Returns saved file path.
    """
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

            # Save pipeline
            saved_path = save_pipeline(
                nutrient=nutrient,
                preprocessing_pipeline=result["best_pipeline"],
                model=result["best_model"],
                models_dir=cfg["paths"]["models_dir"],
            )
            print(f"\n  ✅ Best model: {result['best_model_name']}  |  Test R²: {result['best_test_r2']:.4f}")
            print(f"  💾 Pipeline saved → {saved_path}")

            # Print top 5 important bands
            top5 = result["feature_importances"][:5]
            print(f"  🔬 Top-5 spectral bands: {', '.join(f[0] for f in top5)}")

        except Exception as exc:
            print(f"\n  [ERROR] Training failed for '{nutrient}': {exc}")

    print(f"\n{'='*65}")
    print(f"  Training complete. {len(results)}/{total_nutrients} nutrients trained successfully.")
    print(f"{'='*65}\n")

    return results
