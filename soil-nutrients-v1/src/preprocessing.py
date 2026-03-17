"""
preprocessing.py
Spectral preprocessing: SNV → Savitzky-Golay → StandardScaler.
No PCA — all spectral features used directly.
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------------------
# SNV (Standard Normal Variate)
# ---------------------------------------------------------------------------

class SNVTransformer(BaseEstimator, TransformerMixin):
    """
    Row-wise Standard Normal Variate transformation.
    Each row: x_snv = (x - row_mean) / row_std
    Removes scatter effects and moisture baseline.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        row_mean = X.mean(axis=1, keepdims=True)
        row_std  = X.std(axis=1, keepdims=True)
        # Avoid division by zero for constant rows
        row_std[row_std == 0] = 1.0
        return (X - row_mean) / row_std

    def fit_transform(self, X, y=None, **kwargs):
        return self.fit(X, y).transform(X)


# ---------------------------------------------------------------------------
# Savitzky-Golay Derivative
# ---------------------------------------------------------------------------

class SavitzkyGolayTransformer(BaseEstimator, TransformerMixin):
    """
    Savitzky-Golay 1st derivative applied column-wise across wavelengths.
    Sharpens spectral peaks and removes broad baseline.
    """

    def __init__(self, window_length: int = 5, polyorder: int = 2, deriv: int = 1):
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)
        return savgol_filter(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=self.deriv,
            axis=1,        # Apply across wavelength axis (columns)
        )

    def fit_transform(self, X, y=None, **kwargs):
        return self.fit(X, y).transform(X)


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(cfg: dict) -> Pipeline:
    """
    Build sklearn Pipeline from config settings.
    Steps are conditionally included based on config flags.
    """
    pp = cfg.get("preprocessing", {})
    steps = []

    if pp.get("apply_snv", True):
        steps.append(("snv", SNVTransformer()))

    if pp.get("apply_savgol", True):
        steps.append((
            "savgol",
            SavitzkyGolayTransformer(
                window_length=pp.get("savgol_window", 5),
                polyorder=pp.get("savgol_polyorder", 2),
                deriv=pp.get("savgol_deriv", 1),
            )
        ))

    if pp.get("apply_standard_scaler", True):
        steps.append(("scaler", StandardScaler()))

    if not steps:
        raise ValueError(
            "[ERROR] All preprocessing steps are disabled in config. "
            "Enable at least one of apply_snv, apply_savgol, apply_standard_scaler."
        )

    return Pipeline(steps)


def fit_transform_spectral(
    X_train: np.ndarray,
    X_test: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, Pipeline]:
    """
    Fit preprocessing pipeline on training data, transform both sets.
    Returns (X_train_proc, X_test_proc, fitted_pipeline).
    """
    pipeline = build_preprocessing_pipeline(cfg)
    X_train_proc = pipeline.fit_transform(X_train)
    X_test_proc  = pipeline.transform(X_test)
    return X_train_proc, X_test_proc, pipeline
