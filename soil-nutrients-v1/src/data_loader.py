"""
data_loader.py
Load config and data; apply regex-based column name normalisation.
"""

import re
import yaml
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML config file and return as dict."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found at '{config_path}'. "
            "Ensure you are running from the project root (soil-nutrients-v1/)."
        )
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ---------------------------------------------------------------------------
# Column name normalisation
# ---------------------------------------------------------------------------

# Regex that matches a letter-prefix wavelength column in any of the accepted forms:
#   X(700)  X(700nm)  X(700NM)  X(700Nm)  X(700nM)  X(700nmn)
_WAVELENGTH_RAW = re.compile(
    r'^([a-zA-Z])\((\d+)(?:nmn|[Nn][Mm]|[Nn][Mm]n?)?\)$'
)

def _normalise_col(name: str) -> str:
    """
    Normalise a single column name:
      1. Strip whitespace, lowercase.
      2. Fix wavelength columns → x(NNNnm).
    """
    s = name.strip().lower()
    m = _WAVELENGTH_RAW.match(s)
    if m:
        letter, number = m.group(1).lower(), m.group(2)
        return f"{letter}({number}nm)"
    return s


def normalise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Apply normalisation to all column names.
    Returns (renamed_df, {old_name: new_name}) for columns that changed.
    """
    mapping = {}
    new_cols = []
    for col in df.columns:
        new = _normalise_col(col)
        new_cols.append(new)
        if new != col:
            mapping[col] = new
    df = df.copy()
    df.columns = new_cols
    return df, mapping


# ---------------------------------------------------------------------------
# Column detection
# ---------------------------------------------------------------------------

_SPECTRAL_PAT = re.compile(r'^[a-z]\(\d+nm\)$')

# Maps canonical nutrient name → list of accepted aliases (all lowercase)
_NUTRIENT_ALIASES: dict[str, list[str]] = {
    "n":    ["n", "nitrogen", "n(kg/ha)", "n_kg_ha", "n(kgha)"],
    "p2o5": ["p2o5", "p", "phosphorus", "p2o5(kg/ha)", "p2o5_kg_ha"],
    "k":    ["k", "potassium", "k(kg/ha)", "k_kg_ha", "k(kgha)"],
    "oc":   ["oc", "organic_carbon", "organiccarbon", "oc(%)", "oc_pct"],
    "ca":   ["ca", "calcium", "ca(meq/100g)", "ca_meq_100g"],
    "mg":   ["mg", "magnesium", "mg(meq/100g)", "mg_meq_100g"],
    "s":    ["s", "sulphur", "sulfur", "s(kg/ha)", "s_kg_ha", "s(ppm)", "s_ppm", "sulphur(ppm)", "sulfur(ppm)"],
    "fe":   ["fe", "iron", "fe(ppm)", "fe_ppm"],
    "mn":   ["mn", "manganese", "mn(ppm)", "mn_ppm"],
    "zn":   ["zn", "zinc", "zn(ppm)", "zn_ppm"],
    "cu":   ["cu", "copper", "cu(ppm)", "cu_ppm"],
    "b":    ["b", "boron", "b(ppm)", "b_ppm"],
}


def detect_spectral_columns(df: pd.DataFrame) -> list[str]:
    """Return list of spectral band columns matching ^[a-z](NNNnm)$."""
    return [c for c in df.columns if _SPECTRAL_PAT.match(c)]


def detect_nutrient_columns(df: pd.DataFrame, nutrient_names: list[str]) -> dict[str, str]:
    """
    For each canonical nutrient name, find the matching column in df.
    Returns {canonical_name: actual_col_name}.
    Missing nutrients are omitted with a printed warning.
    """
    cols_lower = {c.lower(): c for c in df.columns}
    found = {}
    for nutrient in nutrient_names:
        aliases = _NUTRIENT_ALIASES.get(nutrient, [nutrient])
        match = None
        for alias in aliases:
            if alias in cols_lower:
                match = cols_lower[alias]
                break
        if match:
            found[nutrient] = match
        else:
            print(
                f"  [SKIP] Nutrient '{nutrient}' not found in data. "
                f"Searched aliases: {aliases}"
            )
    return found


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(file_path: str, max_samples: int = 50000) -> pd.DataFrame:
    """
    Load CSV or Excel file. Normalise column names.
    Sample to max_samples rows if data is larger.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] Training file not found at '{file_path}'.\n"
            "Please place your CSV or Excel file at that path, or update\n"
            "TRAINING_FILE at the top of predict.py."
        )

    suffix = path.suffix.lower()
    if suffix in (".xls", ".xlsx"):
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        # Try CSV as fallback
        try:
            df = pd.read_csv(path)
        except Exception:
            raise ValueError(
                f"[ERROR] Unsupported file type '{suffix}'. Use .csv or .xlsx."
            )

    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns from '{path.name}'")

    df, rename_map = normalise_columns(df)
    if rename_map:
        print(f"  Column normalisation applied to {len(rename_map)} column(s):")
        for old, new in rename_map.items():
            print(f"    '{old}'  →  '{new}'")
    else:
        print("  Column names already normalised — no changes needed.")

    if len(df) > max_samples:
        print(
            f"\n  [WARNING] Dataset has {len(df):,} rows which exceeds max_samples={max_samples:,}.\n"
            f"  Sampling {max_samples:,} rows with random_state=42.\n"
            "  Once accuracy is confirmed, increase max_samples in config.yaml to use all data."
        )
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    return df
