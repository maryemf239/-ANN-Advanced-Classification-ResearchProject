"""Shared code for the WDBC project: data loading, models, evaluation protocol, robustness and XAI.

Every experiment script in `experiments/` imports from this package, so that all models are
trained and evaluated in exactly the same way.
"""
from .data import FEATURES, load_wdbc, load_config, PROJECT_ROOT

__all__ = ["FEATURES", "load_wdbc", "load_config", "PROJECT_ROOT"]
