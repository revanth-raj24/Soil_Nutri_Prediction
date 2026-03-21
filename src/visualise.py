"""
visualise.py
Save all training and EDA figures to reports/figures/.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save(fig, path: str):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-nutrient figures
# ---------------------------------------------------------------------------

def plot_model_comparison(
    nutrient: str,
    leaderboard: list[dict],
    figures_dir: str,
):
    """Bar chart comparing CV R² and Test R² across models."""
    out_dir = _ensure_dir(figures_dir)
    models   = [r["model"] for r in leaderboard]
    cv_r2    = [r["cv_r2"] for r in leaderboard]
    test_r2  = [r["test_r2"] for r in leaderboard]

    x = np.arange(len(models))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, cv_r2,  w, label="CV R²",   color="#4C72B0", alpha=0.85)
    ax.bar(x + w/2, test_r2, w, label="Test R²", color="#DD8452", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("R²")
    ax.set_title(f"Model Comparison — {nutrient.upper()}", fontsize=13, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.axhline(0.70, color="red",    linestyle="--", linewidth=1, label="Min R²=0.70")
    ax.axhline(0.75, color="orange", linestyle="--", linewidth=1, label="Ideal R²=0.75")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_dir / f"model_comparison_{nutrient}.png")


def plot_actual_vs_predicted(
    nutrient: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    figures_dir: str,
):
    """Scatter plot of actual vs predicted values."""
    out_dir = _ensure_dir(figures_dir)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, alpha=0.5, s=20, color="#4C72B0", edgecolors="none")
    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel(f"Actual {nutrient.upper()}")
    ax.set_ylabel(f"Predicted {nutrient.upper()}")
    ax.set_title(f"Actual vs Predicted — {nutrient.upper()}", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, out_dir / f"actual_vs_predicted_{nutrient}.png")


def plot_residuals(
    nutrient: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    figures_dir: str,
):
    """Residuals vs predicted + histogram of residuals."""
    out_dir = _ensure_dir(figures_dir)
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.4, s=15, color="#4C72B0", edgecolors="none")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[0].set_xlabel(f"Predicted {nutrient.upper()}")
    axes[0].set_ylabel("Residual (Actual − Predicted)")
    axes[0].set_title("Residuals vs Predicted")
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"Residual Analysis — {nutrient.upper()}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, out_dir / f"residuals_{nutrient}.png")


def plot_correlation_with_nutrient(
    nutrient: str,
    df: pd.DataFrame,
    spectral_cols: list[str],
    nutrient_col: str,
    figures_dir: str,
):
    """Bar chart of Pearson r between each spectral band and the nutrient."""
    out_dir = _ensure_dir(figures_dir)
    corrs = df[spectral_cols].corrwith(df[nutrient_col])
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = ["#DD8452" if v >= 0 else "#4C72B0" for v in corrs.values]
    ax.bar(range(len(corrs)), corrs.values, color=colors, alpha=0.85)
    ax.set_xticks(range(len(corrs)))
    ax.set_xticklabels(corrs.index, rotation=90, fontsize=8)
    ax.set_ylabel("Pearson r")
    ax.set_title(f"Spectral Band Correlation with {nutrient.upper()}", fontsize=12, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, out_dir / f"correlation_with_{nutrient}.png")


# ---------------------------------------------------------------------------
# Shared figures
# ---------------------------------------------------------------------------

def plot_nutrient_distributions(
    df: pd.DataFrame,
    nutrient_col_map: dict,
    figures_dir: str,
):
    """All 12 nutrient histograms in one figure."""
    out_dir = _ensure_dir(figures_dir)
    nutrients = list(nutrient_col_map.keys())
    n = len(nutrients)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes_flat = axes.flatten()

    for i, nutrient in enumerate(nutrients):
        col = nutrient_col_map[nutrient]
        data = df[col].dropna()
        axes_flat[i].hist(data, bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
        axes_flat[i].set_title(nutrient.upper(), fontsize=10, fontweight="bold")
        axes_flat[i].set_xlabel(col, fontsize=8)
        axes_flat[i].set_ylabel("Count", fontsize=8)
        axes_flat[i].grid(alpha=0.3)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Nutrient Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, out_dir / "nutrient_distributions.png")


def plot_spectral_profiles(
    df: pd.DataFrame,
    spectral_cols: list[str],
    figures_dir: str,
    max_samples: int = 200,
):
    """Mean spectral profile ± std band with individual sample overlay."""
    out_dir = _ensure_dir(figures_dir)
    X = df[spectral_cols].dropna().values
    if len(X) > max_samples:
        idx = np.random.RandomState(42).choice(len(X), max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    # Extract wavelength numbers for x-axis
    wavelengths = []
    for col in spectral_cols:
        import re
        m = re.search(r'\d+', col)
        wavelengths.append(int(m.group()) if m else 0)

    mean_spec = X.mean(axis=0)
    std_spec  = X.std(axis=0)

    fig, ax = plt.subplots(figsize=(12, 5))
    for row in X_sample:
        ax.plot(wavelengths, row, color="lightblue", alpha=0.15, linewidth=0.5)
    ax.fill_between(wavelengths, mean_spec - std_spec, mean_spec + std_spec,
                    alpha=0.3, color="#4C72B0", label="Mean ± 1 SD")
    ax.plot(wavelengths, mean_spec, color="#4C72B0", linewidth=2, label="Mean spectrum")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("NIR Spectral Profiles — Mean ± Std", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, out_dir / "spectral_profiles.png")


def plot_nutrient_correlation_heatmap(
    df: pd.DataFrame,
    spectral_cols: list[str],
    nutrient_col_map: dict,
    figures_dir: str,
):
    """12 nutrients × 21 bands Pearson r heatmap."""
    out_dir = _ensure_dir(figures_dir)
    nutrient_names = list(nutrient_col_map.keys())
    corr_matrix = pd.DataFrame(index=nutrient_names, columns=spectral_cols, dtype=float)

    for nutrient, col in nutrient_col_map.items():
        for band in spectral_cols:
            corr_matrix.loc[nutrient, band] = df[band].corr(df[col])

    fig, ax = plt.subplots(figsize=(max(14, len(spectral_cols) * 0.7), max(5, len(nutrient_names) * 0.5)))
    sns.heatmap(
        corr_matrix.astype(float),
        ax=ax,
        cmap="RdBu_r",
        vmin=-1, vmax=1,
        center=0,
        annot=False,
        linewidths=0.3,
        xticklabels=[c.replace("nm)", "nm").replace("(", "") for c in spectral_cols],
    )
    ax.set_title("Pearson r — 12 Nutrients × Spectral Bands", fontsize=13, fontweight="bold")
    ax.set_xlabel("Spectral Band")
    ax.set_ylabel("Nutrient")
    plt.tight_layout()
    _save(fig, out_dir / "nutrient_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# Master call — save all figures after training
# ---------------------------------------------------------------------------

def save_all_figures(
    df: pd.DataFrame,
    spectral_cols: list[str],
    nutrient_col_map: dict,
    results: dict,
    y_test_dict: dict,
    figures_dir: str,
):
    """
    Generate and save all 48 per-nutrient figures + 3 shared figures.
    """
    print("\n  Saving figures...")

    # Shared
    plot_nutrient_distributions(df, nutrient_col_map, figures_dir)
    plot_spectral_profiles(df, spectral_cols, figures_dir)
    plot_nutrient_correlation_heatmap(df, spectral_cols, nutrient_col_map, figures_dir)

    # Per-nutrient
    for nutrient, result in results.items():
        y_test = result.get("y_test_clean", y_test_dict[nutrient])
        y_pred = result["y_pred_test"]

        plot_model_comparison(nutrient, result["leaderboard"], figures_dir)
        plot_actual_vs_predicted(nutrient, y_test, y_pred, figures_dir)
        plot_residuals(nutrient, y_test, y_pred, figures_dir)
        if nutrient in nutrient_col_map:
            plot_correlation_with_nutrient(
                nutrient, df, spectral_cols, nutrient_col_map[nutrient], figures_dir
            )

    n_figs = 3 + len(results) * 4
    print(f"  ✅ {n_figs} figures saved to '{figures_dir}/'")
