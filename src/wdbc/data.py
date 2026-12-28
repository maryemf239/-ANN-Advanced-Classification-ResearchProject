"""Data loading for the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.

Source: UCI Machine Learning Repository, dataset id 17 (Wolberg, Street & Mangasarian, 1995).
569 patients, 30 real-valued features (10 nucleus measurements x mean / standard error / worst),
357 benign and 212 malignant. No missing values.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_MEASURES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
             "concavity", "concave_points", "symmetry", "fractal_dimension"]
FEATURES = [f"{m}_{s}" for s in ["mean", "se", "worst"] for m in _MEASURES]


def load_config(path=None):
    """Read configs/experiment.json (seeds, folds, robustness levels, XAI settings)."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "experiment.json"
    with open(path) as f:
        return json.load(f)


def load_wdbc(path=None, as_frame=False):
    """Load WDBC.

    Returns X (30 features, the ID column is removed) and y (malignant = 1, benign = 0).
    With as_frame=True, also returns the full DataFrame (with id and diagnosis).
    """
    path = Path(path) if path else PROJECT_ROOT / "data" / "wdbc.data"
    if not path.exists():
        # Fallback: download from UCI (requires internet and the ucimlrepo package)
        from ucimlrepo import fetch_ucirepo
        uci = fetch_ucirepo(id=17)
        df = uci.data.features.copy()
        df.columns = FEATURES
        df.insert(0, "diagnosis", uci.data.targets.iloc[:, 0].values)
        df.insert(0, "id", np.arange(len(df)))
    else:
        df = pd.read_csv(path, header=None, names=["id", "diagnosis"] + FEATURES)
    X = df[FEATURES].to_numpy(dtype=float)
    y = (df["diagnosis"] == "M").astype(int).to_numpy()
    return (X, y, df) if as_frame else (X, y)
