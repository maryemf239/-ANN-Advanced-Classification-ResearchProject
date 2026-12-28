"""The shared evaluation protocol used for every model of the project.

Protocol: stratified 10-fold cross-validation repeated with 5 seeds (0-4) = 50 test folds per model.
In each fold the model is trained once (a fresh clone) on the training part and scored on the test
part. All preprocessing lives inside the model pipeline, so it is learned on the training fold only.

The same fold can also be scored on damaged copies of the test patients (noise, missing values).
The damage is generated once per fold from a seed that depends only on (seed, fold), so every model
receives exactly the same damaged patients.
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]


def fold_metrics(model, X_te, y_te):
    """Seven metrics; malignant = 1 is the positive class, specificity = benign recall."""
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return dict(accuracy=accuracy_score(y_te, pred),
                precision=precision_score(y_te, pred, zero_division=0),
                recall=recall_score(y_te, pred),
                specificity=recall_score(y_te, pred, pos_label=0),
                f1=f1_score(y_te, pred),
                roc_auc=roc_auc_score(y_te, proba),
                pr_auc=average_precision_score(y_te, proba))


def add_noise(X_test, noise_matrix, level, train_std):
    """Gaussian noise; `level` is in units of each feature's training standard deviation."""
    return X_test + noise_matrix * level * train_std


def add_missing(X_test, uniform_matrix, level):
    """Delete (set to NaN) every value whose random number is below `level`."""
    Xm = np.array(X_test, dtype=float, copy=True)
    Xm[uniform_matrix < level] = np.nan
    return Xm


def make_folds(X, y, seeds, n_folds):
    return [(seed, k, tr, te) for seed in seeds
            for k, (tr, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, y))]


def _run_fold(models, X, y, seed, k, tr, te, noise_levels, missing_levels):
    rng = np.random.default_rng(1000 * seed + k)          # same damage for every model
    E = rng.normal(size=X[te].shape)
    U = rng.random(X[te].shape)
    sd = X[tr].std(axis=0)
    rows = []
    for name, model in models.items():
        t0 = time.time()
        fitted = clone(model).fit(X[tr], y[tr])
        row = dict(model=name, seed=seed, fold=k, fit_time=time.time() - t0, **fold_metrics(fitted, X[te], y[te]))
        for lv in noise_levels:
            p = fitted.predict(add_noise(X[te], E, lv, sd))
            row[f"acc_noise_{lv}"] = accuracy_score(y[te], p)
            row[f"rec_noise_{lv}"] = recall_score(y[te], p)
        for lv in missing_levels:
            p = fitted.predict(add_missing(X[te], U, lv))
            row[f"acc_missing_{lv}"] = accuracy_score(y[te], p)
            row[f"rec_missing_{lv}"] = recall_score(y[te], p)
        rows.append(row)
    return rows


def run_protocol(models, X, y, seeds=(0, 1, 2, 3, 4), n_folds=10, noise_levels=(), missing_levels=(),
                 n_jobs=-1):
    """Evaluate every model on the same folds. Returns one row per (model, seed, fold)."""
    jobs = make_folds(X, y, seeds, n_folds)
    out = Parallel(n_jobs=n_jobs)(delayed(_run_fold)(models, X, y, *j, noise_levels, missing_levels)
                                  for j in jobs)
    R = pd.DataFrame([r for rows in out for r in rows])
    return R.sort_values(["model", "seed", "fold"]).reset_index(drop=True)


def summary_table(R, metrics=METRICS):
    """mean ± std over the test folds, in %, sorted by mean accuracy."""
    g = R.groupby("model")
    t = pd.DataFrame({m: (g[m].mean() * 100).round(2).astype(str) + " ± " + (g[m].std() * 100).round(2).astype(str)
                      for m in metrics})
    t["fit_time (s)"] = g["fit_time"].mean().round(3)
    return t.loc[g["accuracy"].mean().sort_values(ascending=False).index]


def corrected_ttest(a, b, n_folds=10):
    """Corrected repeated k-fold t-test (Nadeau & Bengio, 2003) on paired fold scores.

    Returns (mean difference in points, two-sided p-value).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if d.var(ddof=1) == 0:
        return d.mean() * 100, 1.0
    t = d.mean() / np.sqrt((1 / n + 1 / (n_folds - 1)) * d.var(ddof=1))
    return d.mean() * 100, 2 * stats.t.sf(abs(t), df=n - 1)


def holm(pvalues):
    """Holm-Bonferroni adjustment for multiple comparisons."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def compare_to_reference(R, reference, n_folds=10):
    """Corrected t-tests of every model against `reference`, on accuracy and recall, with Holm."""
    ref = R[R.model == reference].sort_values(["seed", "fold"])
    rows = []
    for name in R.model.unique():
        if name == reference:
            continue
        s = R[R.model == name].sort_values(["seed", "fold"])
        da, pa = corrected_ttest(s.accuracy.values, ref.accuracy.values, n_folds)
        dr, pr = corrected_ttest(s.recall.values, ref.recall.values, n_folds)
        rows.append({"model": name, "delta_accuracy_pts": round(da, 2), "p_accuracy": pa,
                     "delta_recall_pts": round(dr, 2), "p_recall": pr})
    T = pd.DataFrame(rows).set_index("model")
    T["p_accuracy_holm"] = holm(T.p_accuracy)
    T["p_recall_holm"] = holm(T.p_recall)
    T["significant_after_holm"] = np.where((T.p_accuracy_holm < 0.05) | (T.p_recall_holm < 0.05), "yes", "no")
    return T.sort_values("delta_accuracy_pts", ascending=False)


def seed_mean_ci(R, model, metric="accuracy", level=0.95):
    """Confidence interval of the mean, computed from the per-seed means."""
    s = R[R.model == model].groupby("seed")[metric].mean() * 100
    if len(s) < 2:
        return s.mean(), (np.nan, np.nan)
    ci = stats.t.interval(level, len(s) - 1, loc=s.mean(), scale=stats.sem(s))
    return s.mean(), ci
