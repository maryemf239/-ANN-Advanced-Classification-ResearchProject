"""Robustness experiment (RQ7): degradation curves under noise, missing values and scarce data.

Models are trained on clean training folds (the RobustANN adds its own damaged copies inside fit)
and tested on damaged copies of the test fold. Every model receives the same damage.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

from .evaluation import add_missing, add_noise, make_folds


def _score(model, X_te, y_te):
    pred = model.predict(X_te)
    return accuracy_score(y_te, pred) * 100, recall_score(y_te, pred) * 100


def _run_fold(models, X, y, seed, k, tr, te, noise_levels, missing_levels, train_fracs, skip_scarce):
    rng = np.random.default_rng(1000 * seed + k)
    E = rng.normal(size=X[te].shape)
    U = rng.random(X[te].shape)
    sd = X[tr].std(axis=0)
    rows = []
    for name, model in models.items():
        fitted = clone(model).fit(X[tr], y[tr])
        for lv in noise_levels:
            a, r = _score(fitted, add_noise(X[te], E, lv, sd), y[te])
            rows.append(dict(model=name, experiment="noise", level=lv, accuracy=a, recall=r, seed=seed, fold=k))
        for lv in missing_levels:
            a, r = _score(fitted, add_missing(X[te], U, lv), y[te])
            rows.append(dict(model=name, experiment="missing", level=lv, accuracy=a, recall=r, seed=seed, fold=k))
        if name in skip_scarce:
            continue
        for frac in train_fracs:
            if frac >= 1.0:
                a, r = _score(fitted, X[te], y[te])
            else:
                small, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)
                a, r = _score(clone(model).fit(X[small], y[small]), X[te], y[te])
            rows.append(dict(model=name, experiment="scarce", level=frac, accuracy=a, recall=r, seed=seed, fold=k))
    return rows


def run_robustness(models, X, y, seeds, n_folds, noise_levels, missing_levels, train_fracs,
                   skip_scarce=(), n_jobs=-1):
    jobs = make_folds(X, y, seeds, n_folds)
    out = Parallel(n_jobs=n_jobs)(delayed(_run_fold)(models, X, y, *j, noise_levels, missing_levels,
                                                     train_fracs, set(skip_scarce)) for j in jobs)
    return pd.DataFrame([r for rows in out for r in rows])


def level_table(R, experiment, metric="accuracy", models=None):
    t = R[R.experiment == experiment].pivot_table(index="model", columns="level", values=metric, aggfunc="mean")
    if models is not None:
        t = t.reindex([m for m in models if m in t.index])
    first, last = t.columns.min(), t.columns.max()
    t["drop (pts)"] = (t[first] - t[last]) if experiment == "scarce" else (t[last] - t[first])
    return t.round(2)


def per_fold(R, model, experiment, level, metric="accuracy"):
    s = R[(R.model == model) & (R.experiment == experiment) & (R.level == level)]
    return s.sort_values(["seed", "fold"])[metric].values


def drop(R, model, experiment, level):
    return per_fold(R, model, experiment, level) - per_fold(R, model, experiment, 0)
