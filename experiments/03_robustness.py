"""Robustness experiment (RQ7, our original contribution): full degradation curves.

Compares the robustness-aware ANN with the paper's ANN and the strongest references under
(1) Gaussian noise on the test patients, (2) missing values (MCAR, mean imputation),
(3) scarce training data. Also tests H7a / H7b and a sensitivity analysis of the noise setting.
"""
import numpy as np
import pandas as pd

from _common import load_wdbc, parse_args, plt
from wdbc.evaluation import corrected_ttest, holm
from wdbc.models import build_models, robust_ann
from wdbc.robustness import drop, level_table, per_fold, run_robustness

args, cfg, TAB, FIG = parse_args(__doc__)
X, y = load_wdbc()
P, RB, RA = cfg["protocol"], cfg["robustness"], cfg["robust_ann"]
allm = build_models(include_keras=False)
names = ["ANN 1x15 (paper)", "Robust ANN (ours)", "Logistic Regression", "Random Forest", "XGBoost (tuned)",
         "Stacking (ANN+RF+XGB+SVM)"]
models = {n: allm[n] for n in names}
sens = {}
for s in RA["sensitivity_noise_std"]:
    sens[f"Robust ANN (noise {s})"] = robust_ann(noise_std=s, mask_prob=RA["mask_prob"], n_copies=RA["n_copies"])
models.update(sens)

R = run_robustness(models, X, y, P["seeds"], P["n_folds"], RB["noise_levels_std"], RB["missing_levels"],
                   RB["train_fractions"], skip_scarce=list(sens))
R.to_csv(TAB / "robustness_folds.csv", index=False)

order = names + list(sens)
for exp in ["noise", "missing", "scarce"]:
    for met in ["accuracy", "recall"]:
        t = level_table(R, exp, met, order)
        t.to_csv(TAB / f"robustness_{exp}_{met}.csv")
        print(f"\n{exp} – {met}\n", t)

# ---------------- hypothesis tests ----------------
REF, OURS = "ANN 1x15 (paper)", "Robust ANN (ours)"
hn, hm, hs = max(RB["noise_levels_std"]), max(RB["missing_levels"]), min(RB["train_fractions"])
rows = []
for n in names:
    if n == REF:
        continue
    for exp, lv in [("noise", hn), ("missing", hm)]:
        d, p = corrected_ttest(drop(R, n, exp, lv), drop(R, REF, exp, lv), P["n_folds"])
        rows.append({"comparison": f"{n} vs paper ANN", "test": f"accuracy drop, {exp} {lv}",
                     "difference_pts (positive = smaller drop)": round(d / 100, 2), "p": p})
T = pd.DataFrame(rows)
T["p_holm"] = holm(T.p)
T.round(4).to_csv(TAB / "robustness_tests.csv", index=False)
print(T.round(3))

clean_d, clean_p = corrected_ttest(per_fold(R, OURS, "noise", 0), per_fold(R, REF, "noise", 0), P["n_folds"])
h7 = pd.DataFrame({
    "result": [f"{clean_d/100:+.2f} pts (p = {clean_p:.3f})",
               f"{(drop(R, OURS, 'noise', hn).mean() - drop(R, REF, 'noise', hn).mean()):+.2f} pts",
               f"{(drop(R, OURS, 'missing', hm).mean() - drop(R, REF, 'missing', hm).mean()):+.2f} pts"]},
    index=["clean accuracy, robust minus paper ANN (H7b: no cost)",
           f"extra accuracy kept under noise {hn} std (H7a)",
           f"extra accuracy kept with {int(hm*100)}% missing (H7a)"])
h7.to_csv(TAB / "robustness_h7.csv")
print(h7)

# ---------------- figures ----------------
style = {REF: ("#B5245B", "-", "o"), OURS: ("#B5245B", "--", "s"), "Logistic Regression": ("#E8A33D", "-", "^"),
         "Random Forest": ("#1E6F80", "-", "D"), "XGBoost (tuned)": ("#2A9D8F", "-", "v"),
         "Stacking (ANN+RF+XGB+SVM)": ("#14213D", "-", "P")}
titles = {"noise": ("Gaussian noise on test patients", "noise level (× training std)"),
          "missing": ("Missing values (mean imputation)", "share of deleted values"),
          "scarce": ("Scarce training data", "share of the training fold used")}
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, exp in zip(ax, ["noise", "missing", "scarce"]):
    t = R[R.experiment == exp].groupby(["model", "level"]).accuracy.mean()
    for n in names:
        c, ls, mk = style[n]
        a.plot(t[n].index, t[n].values, color=c, ls=ls, marker=mk, label=n)
    a.set_title(titles[exp][0]); a.set_xlabel(titles[exp][1]); a.set_ylabel("accuracy (%)"); a.grid(alpha=.3)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "robustness_curves.png", dpi=150); plt.close()

fig, a = plt.subplots(figsize=(7, 4.5))
t = R[R.experiment == "noise"].groupby(["model", "level"]).accuracy.mean()
for n, c in [(REF, "#B5245B"), (OURS, "#14213D")] + [(k, None) for k in sens]:
    a.plot(t[n].index, t[n].values, marker="o", label=n, color=c)
a.set_title("Sensitivity of the robust ANN to its training-noise setting")
a.set_xlabel("test noise level (× training std)"); a.set_ylabel("accuracy (%)"); a.grid(alpha=.3); a.legend()
plt.tight_layout(); plt.savefig(FIG / "robustness_sensitivity.png", dpi=150); plt.close()
print("Saved to", TAB, "and", FIG)
