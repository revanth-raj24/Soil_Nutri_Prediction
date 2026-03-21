"""
gpu_utils.py
GPU detection and configuration utilities for soil-nutrients-v1.

Supports:
  - CUDA detection via nvidia-smi (no torch dependency required)
  - LightGBM GPU  (device='gpu')
  - XGBoost GPU   (device='cuda' for xgb>=2.0, tree_method='gpu_hist' for older)
  - RandomForest GPU via RAPIDS cuML (optional; falls back to sklearn on CPU)

Fallback policy: if GPU is requested but unavailable, silently falls back to
CPU so the pipeline never crashes due to hardware differences.
"""

import logging
import subprocess

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hardware probing
# ---------------------------------------------------------------------------

def detect_cuda() -> bool:
    """
    Return True if a CUDA-capable GPU is visible via nvidia-smi.
    Does NOT require PyTorch or any CUDA runtime to be importable.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def detect_cuml() -> bool:
    """Return True if RAPIDS cuML is importable (GPU RandomForest support)."""
    try:
        import cuml  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------

def get_gpu_config(cfg: dict) -> dict:
    """
    Resolve effective GPU flags from config, accounting for actual hardware.

    Returns a dict:
        {
          "enabled":        bool,   # any GPU acceleration active
          "lgbm":           bool,   # LightGBM on GPU
          "xgb":            bool,   # XGBoost on GPU
          "rf_cuml":        bool,   # RandomForest via cuML
          "cuda_available": bool,   # raw hardware probe result
          "cuml_available": bool,   # raw cuML probe result
          "cv_n_jobs":      int,    # n_jobs for cross_val_score (1 when GPU active)
        }
    """
    gpu_section = cfg.get("gpu", {})
    master_enabled = gpu_section.get("enabled", False)

    _disabled = {
        "enabled": False,
        "lgbm": False,
        "xgb": False,
        "rf_cuml": False,
        "cuda_available": False,
        "cuml_available": False,
        "cv_n_jobs": -1,
    }

    if not master_enabled:
        return _disabled

    cuda_available = detect_cuda()
    cuml_available = detect_cuml()

    if not cuda_available:
        logger.warning(
            "GPU acceleration is enabled in config.yaml but no CUDA device was detected. "
            "Falling back to CPU for all models."
        )
        return _disabled

    lgbm_gpu = gpu_section.get("lgbm_gpu", True)
    xgb_gpu  = gpu_section.get("xgb_gpu", True)
    rf_gpu   = gpu_section.get("rf_gpu", True) and cuml_available

    if gpu_section.get("rf_gpu", True) and not cuml_available:
        logger.info(
            "RandomForest GPU requested (rf_gpu: true) but cuML is not installed. "
            "RandomForest will run on CPU (sklearn). "
            "Install RAPIDS cuML to enable GPU RandomForest: "
            "https://rapids.ai/start.html"
        )

    any_gpu = lgbm_gpu or xgb_gpu or rf_gpu

    # When GPU models are active, cross_val_score must use n_jobs=1 to avoid
    # spawning multiple processes that each try to acquire the same CUDA context.
    cv_n_jobs = 1 if any_gpu else -1

    return {
        "enabled":        any_gpu,
        "lgbm":           lgbm_gpu,
        "xgb":            xgb_gpu,
        "rf_cuml":        rf_gpu,
        "cuda_available": cuda_available,
        "cuml_available": cuml_available,
        "cv_n_jobs":      cv_n_jobs,
    }


def log_gpu_status(gpu_config: dict) -> None:
    """Print a concise GPU status block to stdout."""
    if not gpu_config["cuda_available"]:
        print("  🖥️  GPU: No CUDA device detected — running on CPU")
        return

    lines = ["  🚀 GPU acceleration active:"]
    lines.append(f"     LightGBM  → {'GPU  ✓' if gpu_config['lgbm']   else 'CPU  (disabled)'}")
    lines.append(f"     XGBoost   → {'GPU  ✓' if gpu_config['xgb']    else 'CPU  (disabled)'}")
    rf_label = (
        "GPU  ✓ (cuML)"
        if gpu_config["rf_cuml"]
        else ("CPU  (cuML not installed)" if gpu_config["cuda_available"] else "CPU  (disabled)")
    )
    lines.append(f"     RandomForest → {rf_label}")
    print("\n".join(lines))
