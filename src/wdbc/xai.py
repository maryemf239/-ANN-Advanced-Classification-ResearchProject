"""Explainable AI (RQ6): permutation importance and SHAP, and agreement between models."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance

SIZE_SHAPE = {"radius", "perimeter", "area", "concavity", "concave_points", "compactness"}


def permutation_table(fitted_models, X_te, y_te, features, n_repeats=20, seed=0):
    """Drop in ROC-AUC when each feature is shuffled (mean over n_repeats)."""
    out = {}
    for name, m in fitted_models.items():
        r = permutation_importance(m, X_te, y_te, scoring="roc_auc", n_repeats=n_repeats, random_state=seed, n_jobs=-1)
        out[name] = pd.Series(r.importances_mean, index=features)
    return pd.DataFrame(out)


def shap_kernel(model, background, X_explain, nsamples=1000, seed=0):
    """Model-agnostic Kernel SHAP on P(malignant). Returns (values, expected value)."""
    import shap
    np.random.seed(seed)        # Kernel SHAP samples feature coalitions at random: fix it for reproducibility
    ex = shap.KernelExplainer(lambda Z: model.predict_proba(Z)[:, 1], background)
    return ex.shap_values(X_explain, nsamples=nsamples, silent=True), ex.expected_value


def shap_tree(pipeline, X_explain):
    """Exact TreeSHAP for the tree model at the end of a pipeline (malignant class)."""
    import shap
    sv = np.asarray(shap.TreeExplainer(pipeline.steps[-1][1]).shap_values(X_explain))
    return sv[:, :, 1] if sv.ndim == 3 else sv


def shares(shap_values_by_model, features):
    """Mean |SHAP| per feature, normalised to a share of the total (comparable across models)."""
    imp = pd.DataFrame({n: np.abs(v).mean(axis=0) for n, v in shap_values_by_model.items()}, index=features)
    return imp / imp.sum()


def agreement(importance_table, k=5):
    """Top-k overlap and Spearman rank correlation between every pair of models."""
    names = importance_table.columns
    ov = pd.DataFrame(index=names, columns=names, dtype=float)
    rho = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            ov.loc[a, b] = len(set(importance_table[a].nlargest(k).index) & set(importance_table[b].nlargest(k).index))
            rho.loc[a, b] = stats.spearmanr(importance_table[a], importance_table[b])[0]
    return ov.astype(int), rho.round(2)


def size_shape_share(share_table):
    cols = [f for f in share_table.index if f.rsplit("_", 1)[0] in SIZE_SHAPE]
    return share_table.loc[cols].sum()
