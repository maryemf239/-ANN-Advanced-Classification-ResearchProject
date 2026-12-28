"""Explainable AI (RQ6 / H6): which features drive the ANNs and the tree ensembles, and do they agree?

Setting: one stratified 70/30 split (seed 0); models trained on the 70 %, explained on the 30 %.
- Permutation importance (drop in ROC-AUC when a feature is shuffled, 20 repeats)
- SHAP: Kernel SHAP for the ANNs (model-agnostic), TreeSHAP for Random Forest and XGBoost
- Agreement: top-5 overlap and Spearman correlation of the SHAP rankings
- A local explanation of one malignant test patient
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from _common import load_wdbc, parse_args, plt
from wdbc import FEATURES
from wdbc.models import build_models
from wdbc.xai import agreement, permutation_table, shap_kernel, shap_tree, shares, size_shape_share

args, cfg, TAB, FIG = parse_args(__doc__)
XC = cfg["xai"]
if args.fast:
    XC["shap_nsamples"], XC["permutation_repeats"] = 200, 5
X, y = load_wdbc()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=XC["test_size"], stratify=y, random_state=XC["split_seed"])
if args.fast:
    Xte, yte = Xte[:40], yte[:40]

allm = build_models(include_keras=False)
ann_names = ["ANN 1x15 (paper)", "Robust ANN (ours)"]
tree_names = ["Random Forest", "XGBoost (tuned)"]
fitted = {n: clone(allm[n]).fit(Xtr, ytr) for n in ann_names + tree_names + ["Logistic Regression"]}

# ---------------- permutation importance ----------------
PI = permutation_table(fitted, Xte, yte, FEATURES, XC["permutation_repeats"], seed=0)
PI.round(4).to_csv(TAB / "xai_permutation_importance.csv")
print("Largest ROC-AUC drop per model (points):\n", (PI.max() * 100).round(2))

# ---------------- SHAP ----------------
rng = np.random.default_rng(0)
background = Xtr[rng.choice(len(Xtr), XC["shap_background"], replace=False)]
SV, base = {}, {}
for n in ann_names:
    SV[n], base[n] = shap_kernel(fitted[n], background, Xte, XC["shap_nsamples"])
for n in tree_names:
    pipe = fitted[n]
    SV[n] = shap_tree(pipe, pipe[:-1].transform(Xte))
SH = shares(SV, FEATURES)
SH.round(4).to_csv(TAB / "xai_shap_share.csv")
ov, rho = agreement(SH, k=5)
ov.to_csv(TAB / "xai_top5_overlap.csv"); rho.to_csv(TAB / "xai_spearman.csv")
ss = size_shape_share(SH).round(3)
top5 = pd.DataFrame({n: SH[n].nlargest(5).index.tolist() for n in SH.columns})
top5.to_csv(TAB / "xai_top5_features.csv", index=False)
print("Top-5 features (SHAP):\n", top5)
print("Share of importance on size/shape features:\n", ss)
print("Top-5 overlap:\n", ov, "\nSpearman:\n", rho)

ann_tree_overlap = ov.loc["ANN 1x15 (paper)", tree_names]
ann_tree_rho = rho.loc["ANN 1x15 (paper)", tree_names]
part1 = bool((ss > 0.5).all())
part2 = bool((ann_tree_overlap >= 3).all() and (ann_tree_rho >= 0.6).all())
verdict = "supported" if part1 and part2 else ("partly supported" if part1 or part2 else "not supported")
h6 = pd.DataFrame({"result": [
    ", ".join(f"{k}: {v:.1%}" for k, v in ss.items()),
    "yes" if part1 else "no",
    ", ".join(f"{k}: overlap {ann_tree_overlap[k]}/5, Spearman {ann_tree_rho[k]:.2f}" for k in tree_names),
    "yes" if part2 else "no", verdict]},
    index=["share of SHAP importance on size/shape features", "H6 part 1: size/shape dominate every model",
           "paper ANN vs trees", "H6 part 2: ANN and trees agree (overlap >= 3 and Spearman >= 0.6)", "H6 verdict"])
h6.to_csv(TAB / "xai_h6.csv")
print(h6)

# ---------------- figures ----------------
top = SH.mean(axis=1).nlargest(12).index[::-1]
fig, ax = plt.subplots(figsize=(9, 6))
yy = np.arange(len(top)); w = 0.2
for i, (n, c) in enumerate(zip(SH.columns, ["#B5245B", "#E07A9B", "#1E6F80", "#2A9D8F"])):
    ax.barh(yy + (i - 1.5) * w, SH.loc[top, n] * 100, w, label=n, color=c)
ax.set_yticks(yy); ax.set_yticklabels(top); ax.set_xlabel("share of total mean |SHAP| (%)")
ax.set_title("Global SHAP importance (12 most important features on average)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "xai_shap_global.png", dpi=150); plt.close()

# local explanation: the hardest malignant test patient (lowest P(malignant) among true malignant cases,
# a missed cancer = false negative): an error analysis that shows what the ANN relied on

p = fitted["ANN 1x15 (paper)"].predict_proba(Xte)[:, 1]
idx = int(np.argmin(np.where(yte == 1, p, 2)))
contrib = pd.Series(SV["ANN 1x15 (paper)"][idx], index=FEATURES)
topc = contrib.reindex(contrib.abs().nlargest(10).index)[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(topc.index, topc.values, color=np.where(topc.values > 0, "#B5245B", "#1E6F80"))
ax.set_title(f"Why the ANN missed malignant test patient {idx}: base {float(base['ANN 1x15 (paper)']):.2f} → "
             f"P(malignant) {p[idx]:.2f}")
ax.set_xlabel("contribution to P(malignant)")
plt.tight_layout(); plt.savefig(FIG / "xai_local_patient.png", dpi=150); plt.close()
contrib.sort_values(key=np.abs, ascending=False).round(4).to_csv(TAB / "xai_local_patient.csv")
print("Saved to", TAB, "and", FIG)
