"""
models.py
Define LightGBM, XGBoost, and RandomForest regressors.

GPU acceleration is applied when gpu_config (from gpu_utils.get_gpu_config)
indicates that CUDA is available and the per-model flag is True.
Fallback to CPU is automatic if any GPU initialisation fails.
"""

import logging

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.cross_decomposition import PLSRegression
import numpy as np

logger = logging.getLogger(__name__)


def get_models(random_seed: int = 42, gpu_config: dict | None = None) -> dict:
    """
    Return dict of {model_name: estimator} for all three model types.

    Parameters
    ----------
    random_seed : int
        Seed passed to all estimators for reproducibility.
    gpu_config : dict | None
        Output of gpu_utils.get_gpu_config(cfg). When None or empty,
        all models run on CPU (original behaviour preserved).
    """
    if gpu_config is None:
        gpu_config = {}

    # ------------------------------------------------------------------ #
    # LightGBM
    # ------------------------------------------------------------------ #
    lgbm_kwargs: dict = {}
    if gpu_config.get("lgbm"):
        lgbm_kwargs["device"] = "gpu"
        # n_jobs is not used by LightGBM GPU; omit to avoid confusing logs
        logger.info("LightGBM: GPU mode enabled (device='gpu').")
    else:
        lgbm_kwargs["n_jobs"] = -1

    lgbm = LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=random_seed,
        verbose=-1,
        **lgbm_kwargs,
    )

    # ------------------------------------------------------------------ #
    # XGBoost — version-aware GPU parameter
    # ------------------------------------------------------------------ #
    xgb_kwargs: dict = {}
    if gpu_config.get("xgb"):
        try:
            import xgboost as _xgb_pkg
            _xgb_ver = tuple(int(x) for x in _xgb_pkg.__version__.split(".")[:2])
            if _xgb_ver >= (2, 0):
                xgb_kwargs["device"] = "cuda"
            else:
                # Legacy GPU flag for XGBoost < 2.0
                xgb_kwargs["tree_method"] = "gpu_hist"
            logger.info(
                f"XGBoost: GPU mode enabled (xgb=={_xgb_pkg.__version__}, "
                f"params={xgb_kwargs})."
            )
        except Exception as exc:
            logger.warning(f"XGBoost GPU setup failed ({exc}). Falling back to CPU.")
            xgb_kwargs["n_jobs"] = -1
    else:
        xgb_kwargs["n_jobs"] = -1

    xgb = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=random_seed,
        verbosity=0,
        **xgb_kwargs,
    )

    # ------------------------------------------------------------------ #
    # RandomForest — cuML GPU if available, else sklearn CPU
    # ------------------------------------------------------------------ #
    rf = _build_random_forest(random_seed, gpu_config)

    # ------------------------------------------------------------------ #
    # PLSRegression — Industry standard for spectroscopy
    # ------------------------------------------------------------------ #
    pls = PLSRegression(n_components=5)

    # ------------------------------------------------------------------ #
    # Highly Regularized Baselines — Prevents deep negative R2
    # ------------------------------------------------------------------ #
    from sklearn.linear_model import Ridge, ElasticNet
    ridge = Ridge(alpha=100.0, random_state=random_seed)
    enet  = ElasticNet(alpha=0.5, l1_ratio=0.5, random_state=random_seed)

    return {
        "LightGBM":     lgbm,
        "XGBoost":      xgb,
        "RandomForest": rf,
        "PLSRegression": pls,
        "Ridge":        ridge,
        "ElasticNet":   enet,
    }


def _build_random_forest(random_seed: int, gpu_config: dict):
    """
    Build RandomForest estimator.
    Uses cuML GPU implementation if gpu_config['rf_cuml'] is True and cuML
    is importable; otherwise falls back to sklearn's CPU implementation.
    """
    if gpu_config.get("rf_cuml"):
        try:
            from cuml.ensemble import RandomForestRegressor as cuRFR

            rf = cuRFR(
                n_estimators=500,
                max_depth=16,          # cuML default; None is not accepted
                min_samples_leaf=2,
                max_features=0.7,
                random_state=random_seed,
                n_streams=1,           # deterministic (single GPU stream)
            )
            logger.info("RandomForest: cuML GPU mode enabled.")
            return rf
        except Exception as exc:
            logger.warning(
                f"cuML RandomForest initialisation failed ({exc}). "
                "Falling back to sklearn CPU."
            )

    return RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=random_seed,
        n_jobs=-1,
    )


def get_feature_importances(model, feature_names: list[str]) -> list[tuple[str, float]]:
    """
    Extract feature importances from a fitted model.
    Returns sorted list of (feature_name, importance) descending.
    Works for LightGBM, XGBoost, RandomForest, and PLSRegression.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        # For PLSRegression, use absolute coefficients
        coef = model.coef_
        if coef.ndim > 1:
            coef = coef.ravel()
        importances = np.abs(coef)
    else:
        raise AttributeError(
            f"Model {type(model).__name__} does not expose feature_importances_ or coef_."
        )
    paired = list(zip(feature_names, importances))
    paired.sort(key=lambda x: x[1], reverse=True)
    return paired
