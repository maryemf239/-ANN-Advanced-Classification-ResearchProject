"""Exploratory data analysis: class balance, class separation, feature redundancy."""
import numpy as np
import pandas as pd
import seaborn as sns

from _common import load_wdbc, parse_args, plt

args, cfg, TAB, FIG = parse_args(__doc__)
X, y, df = load_wdbc(as_frame=True)
feats = [c for c in df.columns if c not in ("id", "diagnosis")]
Xd = df[feats]

summary = pd.DataFrame({"value": [len(df), len(feats), int(y.sum()), int((y == 0).sum()),
                                  int(Xd.isnull().sum().sum()), int(df.duplicated().sum())]},
                       index=["patients", "features", "malignant", "benign", "missing values", "duplicate rows"])
summary.to_csv(TAB / "dataset_summary.csv")
print(summary)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
counts = pd.Series(y).map({0: "Benign", 1: "Malignant"}).value_counts()
ax[0].bar(counts.index, counts.values, color=["#1E6F80", "#B5245B"])
for i, v in enumerate(counts.values):
    ax[0].text(i, v + 5, f"{v} ({v / len(y):.1%})", ha="center")
ax[0].set_title("Class distribution"); ax[0].set_ylabel("Number of patients")
key = ["radius_worst", "area_worst", "concave_points_worst", "texture_mean"]
z = (Xd[key] - Xd[key].mean()) / Xd[key].std()
long = z.assign(Diagnosis=np.where(y == 1, "Malignant", "Benign")).melt(id_vars="Diagnosis")
sns.boxplot(data=long, x="variable", y="value", hue="Diagnosis", ax=ax[1],
            palette={"Benign": "#1E6F80", "Malignant": "#B5245B"})
ax[1].set_title("Key features by class (standardised)"); ax[1].set_xlabel(""); ax[1].set_ylabel("z-score")
plt.tight_layout(); plt.savefig(FIG / "eda_classes.png", dpi=150); plt.close()

mean_cols = [c for c in feats if c.endswith("_mean")]
plt.figure(figsize=(8, 6.5))
sns.heatmap(Xd[mean_cols].corr(), cmap="coolwarm", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
            xticklabels=[c[:-5] for c in mean_cols], yticklabels=[c[:-5] for c in mean_cols])
plt.title("Correlation between the 10 'mean' features")
plt.tight_layout(); plt.savefig(FIG / "eda_correlation.png", dpi=150); plt.close()

c = Xd.corr().abs()
pairs = c.where(np.triu(np.ones(c.shape, dtype=bool), k=1)).stack().sort_values(ascending=False).head(10).round(3)
pairs.rename("abs_correlation").to_csv(TAB / "most_correlated_pairs.csv")
print(pairs)
