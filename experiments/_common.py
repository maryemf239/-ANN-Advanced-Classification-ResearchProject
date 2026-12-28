"""Helpers shared by the experiment scripts (paths, --fast option, plotting colours)."""
import argparse
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401

from wdbc import load_config, load_wdbc  # noqa: E402,F401

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

COLORS = {"ANN": "#B5245B", "ANN ensemble": "#E07A9B", "Stacking": "#14213D", "Tree ensemble": "#1E6F80",
          "Linear reference": "#E8A33D", "Kernel reference": "#C9A227"}


def parse_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--fast", action="store_true",
                   help="tiny run (1 seed, 5 folds) only to check that the code works; results go to results/fast/")
    args = p.parse_args()
    cfg = load_config()
    out_t, out_f = TABLES, FIGURES
    if args.fast:
        cfg["protocol"]["seeds"] = cfg["fast_mode"]["seeds"]
        cfg["protocol"]["n_folds"] = cfg["fast_mode"]["n_folds"]
        out_t = ROOT / "results" / "fast" / "tables"
        out_f = ROOT / "results" / "fast" / "figures"
        out_t.mkdir(parents=True, exist_ok=True)
        out_f.mkdir(parents=True, exist_ok=True)
    return args, cfg, out_t, out_f
