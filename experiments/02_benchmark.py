"""Main benchmark: every final model of the team under the shared protocol.

Outputs (results/tables, results/figures):
- benchmark_folds.csv        one row per model x seed x fold (clean metrics + robustness check)
- benchmark_summary.csv      mean ± std over the test folds, with family, member and settings
- significance_vs_paper.csv  corrected t-tests against the paper's ANN, Holm-adjusted
- reproduction_h1.csv        the paper's ANN vs the published numbers (RQ1 / H1)
- robustness_check.csv       accuracy and recall under noise and missing values, for every model
- benchmark_chart.png
"""
import time

import numpy as np
import pandas as pd

from _common import COLORS, load_wdbc, parse_args, plt
from wdbc.evaluation import compare_to_reference, run_protocol, seed_mean_ci, summary_table
from wdbc.models import MODEL_INFO, build_models

args, cfg, TAB, FIG = parse_args(__doc__)
X, y = load_wdbc()
P, RB = cfg["protocol"], cfg["robustness"]
models = build_models(include_keras=True)
keras = {k: v for k, v in models.items() if "Keras" in k}
others = {k: v for k, v in models.items() if k not in keras}

t0 = time.time()
R = run_protocol(others, X, y, P["seeds"], P["n_folds"], RB["benchmark_noise_levels_std"],
                 RB["benchmark_missing_levels"], n_jobs=-1)
print(f"scikit-learn models: {time.time() - t0:.0f} s")
t0 = time.time()
R = pd.concat([R, run_protocol(keras, X, y, P["seeds"], P["n_folds"], RB["benchmark_noise_levels_std"],
                               RB["benchmark_missing_levels"], n_jobs=1)])   # TensorFlow: one fold at a time
print(f"Keras model: {time.time() - t0:.0f} s")
R.to_csv(TAB / "benchmark_folds.csv", index=False)

# ---------------- summary table ----------------
S = summary_table(R)
info = pd.DataFrame(MODEL_INFO, index=["family", "member", "settings"]).T
S = info.reindex(S.index).join(S)
S.to_csv(TAB / "benchmark_summary.csv")
pd.set_option("display.width", 250)
print(S.drop(columns=["settings"]))

# ---------------- significance against the paper's ANN ----------------
REF = "ANN 1x15 (paper)"
T = compare_to_reference(R, REF, P["n_folds"])
T.round(4).to_csv(TAB / "significance_vs_paper.csv")
print(T.round(3))

# ---------------- RQ1 / H1: reproduction of the paper's 98.8 % ----------------
r = R[R.model == REF]
mean, ci = seed_mean_ci(R, REF, "accuracy")
h1 = pd.DataFrame({
    "paper (Rahman et al., 2021)": ["98.8", "see paper (positive class = benign there)", "see paper"],
    "our reproduction (mean ± std over folds)": [f"{r.accuracy.mean()*100:.2f} ± {r.accuracy.std()*100:.2f}",
                                                 f"{r.recall.mean()*100:.2f} ± {r.recall.std()*100:.2f}",
                                                 f"{r.specificity.mean()*100:.2f} ± {r.specificity.std()*100:.2f}"]},
    index=["accuracy", "malignant recall", "benign recall (specificity)"])
h1.loc["95% CI of mean accuracy (seed means)"] = ["", f"[{ci[0]:.2f}, {ci[1]:.2f}]"]
h1.loc["share of test folds >= 98.8 %"] = ["", f"{(r.accuracy * 100 >= 98.8).mean():.0%}"]
rejected = (mean >= 98.8) and (ci[0] > 98)
h1.loc["H1 verdict"] = ["", "rejected (paper confirmed)" if rejected else "supported (98.8 % is optimistic)"]
h1.to_csv(TAB / "reproduction_h1.csv")
print(h1)

# ---------------- robustness check for every model ----------------
g = R.groupby("model")
rob = pd.DataFrame({"clean accuracy": g.accuracy.mean() * 100})
for lv in RB["benchmark_noise_levels_std"]:
    rob[f"accuracy, noise {lv} std"] = g[f"acc_noise_{lv}"].mean() * 100
for lv in RB["benchmark_missing_levels"]:
    rob[f"accuracy, {int(lv*100)}% missing"] = g[f"acc_missing_{lv}"].mean() * 100
hi_n, hi_m = max(RB["benchmark_noise_levels_std"]), max(RB["benchmark_missing_levels"])
rob[f"recall, noise {hi_n} std"] = g[f"rec_noise_{hi_n}"].mean() * 100
rob[f"recall, {int(hi_m*100)}% missing"] = g[f"rec_missing_{hi_m}"].mean() * 100
rob["drop, strongest noise"] = rob[f"accuracy, noise {hi_n} std"] - rob["clean accuracy"]
rob["drop, most missing"] = rob[f"accuracy, {int(hi_m*100)}% missing"] - rob["clean accuracy"]
rob = rob.loc[S.index].round(2)
rob.to_csv(TAB / "robustness_check.csv")

# ---------------- chart ----------------
order = list(S.index)
acc = g.accuracy.mean().loc[order] * 100; acc_s = g.accuracy.std().loc[order] * 100
rec = g.recall.mean().loc[order] * 100; rec_s = g.recall.std().loc[order] * 100
yy = np.arange(len(order)); h = 0.38
fig, ax = plt.subplots(figsize=(10.5, 8.5))
ax.barh(yy - h / 2, acc, h, xerr=acc_s, capsize=3, color=[COLORS.get(MODEL_INFO[n][0], "#7A869A") for n in order],
        label="Accuracy (colour = family)")
ax.barh(yy + h / 2, rec, h, xerr=rec_s, capsize=3, color="#BBBBBB", label="Malignant recall")
ax.axvline(98.8, color="black", ls="--", lw=1); ax.text(98.85, -0.9, "Paper: 98.8 %", fontsize=9)
ax.set_yticks(yy); ax.set_yticklabels([f"{n}  [{MODEL_INFO[n][0]}]" for n in order]); ax.invert_yaxis()
ax.set_xlim(84, 101.5); ax.set_xlabel("% (mean ± std over test folds)"); ax.legend(loc="lower right")
ax.set_title(f"All models, same protocol (stratified {P['n_folds']}-fold × {len(P['seeds'])} seeds)")
plt.tight_layout(); plt.savefig(FIG / "benchmark_chart.png", dpi=150); plt.close()
print("Saved to", TAB, "and", FIG)
