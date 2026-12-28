"""RQ3 / H3: does the paper's 70/15/15 partition matter?

The paper tests four partitions (train / validation / test): 50/25/25, 60/20/20, 70/15/15, 80/10/10.
We train the paper's ANN (1 x 15 sigmoid) on the training part of each partition, repeated with 30 seeds
(a new random stratified partition and a new weight initialisation each time), and score it on the test
part. The validation part is held out and not used (no model selection happens here), so each
partition differs only by how many patients are used to train and to test.
H3 is rejected if the partitions differ significantly (Kruskal-Wallis test, p < 0.05).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from _common import load_wdbc, parse_args, plt

args, cfg, TAB, FIG = parse_args(__doc__)
X, y = load_wdbc()
n_seeds = 5 if args.fast else 30
partitions = {"50/25/25": (0.50, 0.25), "60/20/20": (0.60, 0.20), "70/15/15": (0.70, 0.15), "80/10/10": (0.80, 0.10)}

rows = []
for name, (tr, va) in partitions.items():
    for seed in range(n_seeds):
        X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=tr, stratify=y, random_state=seed)
        X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, train_size=va / (1 - tr), stratify=y_rest,
                                                  random_state=seed)
        sc = StandardScaler().fit(X_tr)                      # learned on the training part only
        # Same network and training as in the shared benchmark. The validation part is kept aside
        # (not used for training), exactly as the partition prescribes; it is not used to pick a model.
        net = MLPClassifier(hidden_layer_sizes=(15,), activation="logistic", max_iter=2000, random_state=seed)
        net.fit(sc.transform(X_tr), y_tr)
        p = net.predict(sc.transform(X_te))
        rows.append(dict(partition=name, seed=seed, test_size=len(y_te), accuracy=accuracy_score(y_te, p) * 100,
                         recall=recall_score(y_te, p) * 100))
R = pd.DataFrame(rows)
R.to_csv(TAB / "split_ratios_runs.csv", index=False)

S = R.groupby("partition").agg(test_patients=("test_size", "first"), mean_accuracy=("accuracy", "mean"),
                               std_accuracy=("accuracy", "std"), mean_recall=("recall", "mean"),
                               std_recall=("recall", "std")).round(2)
H, p = stats.kruskal(*[g.accuracy.values for _, g in R.groupby("partition")])
S.loc["Kruskal-Wallis on accuracy"] = [np.nan, round(H, 3), round(p, 4), np.nan, np.nan]
S.to_csv(TAB / "split_ratios_h3.csv")
print(S)
print("H3:", "rejected (partition matters)" if p < 0.05 else "supported (no significant effect of the partition)")
spread_between = R.groupby("partition").accuracy.mean().std()
spread_within = R.groupby("partition").accuracy.std().mean()
print(f"spread between partitions {spread_between:.2f} pts vs spread between seeds {spread_within:.2f} pts")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.boxplot([R[R.partition == k].accuracy for k in partitions], tick_labels=list(partitions))
ax.axhline(98.8, color="#B5245B", ls="--", lw=1, label="paper: 98.8 %")
ax.set_ylabel("test accuracy (%)"); ax.set_xlabel("train / validation / test partition")
ax.set_title(f"Paper ANN, {n_seeds} random partitions each (Kruskal-Wallis p = {p:.2f})"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "split_ratios.png", dpi=150); plt.close()
