# Team contributions – best version and best result of each member

The professor asked every member to implement a **different ANN** and an ensemble method, and the final
work to compare them fairly. For each member: the notebook to open, the best version kept, the result
reported *in the member's notebook* (development result, often on one split) and the result of the
**same model under the shared protocol** (stratified 10-fold × 5 seeds = 50 test folds, `results/tables/benchmark_summary.csv`).
**In the report and the slides, quote the shared-protocol number**: it is the only one that is comparable across members.

> Replace *Member 1 … Member 6* by your names before pushing.

| Member | Role | Notebook(s) | Best ANN (shared protocol) | Best other model (shared protocol) |
|---|---|---|---|---|
| Member 1 | Reproduction, Taguchi L9, reinforcement learning | `notebooks/members/1_reproduction_taguchi_rl/` | ANN Taguchi L9 / RL: **97.86 ± 2.01 %**, best specificity 99.27 % | – (RL agent, optional part) |
| Member 2 (Marime) | Deep ANN (Keras), Random Search, BatchNorm, SHAP | `notebooks/members/2_deep_ann_keras/` | ANN deep + Dropout: **97.05 ± 2.14 %**, smallest accuracy drop under noise among the full-feature ANNs (−5.5 pts) | – |
| Member 3 | Gradient Boosting / XGBoost, ANN tuned with Optuna | `notebooks/members/3_ann_optuna_gb_xgboost/` | ANN Optuna: **97.75 ± 1.63 %** (smallest std of all ANNs) | XGBoost tuned 96.94 %, Gradient Boosting 96.56 % |
| Member 4 | AdaBoost, ensembles of ANNs | `notebooks/members/4_adaboost_ann_ensembles/` | 10 bagged ANNs: **97.72 ± 1.82 %**, recall 96.33 % | AdaBoost 200 stumps 97.54 % (best tree ensemble) |
| Member 5 | Bagging, ANN with feature selection | `notebooks/members/5_bagging_feature_selection/` | ANN decorrelated features: **96.87 ± 2.25 %** (about 23 of 30 features kept) | Bagging 100 trees 96.03 % |
| Member 6 (Safa) | Shared evaluation, Random Forest, Stacking, **robustness-aware ANN (original contribution)**, group comparison, XAI | `notebooks/00_final_comparison_robustness_xai/`, `src/`, `experiments/` | Robust ANN: **97.89 ± 1.70 %** (best ANN), recall 96.14 % | **Stacking 98.17 ± 1.81 % – best model overall**; Random Forest 96.06 % |

Reference for everyone: the paper's ANN (1 × 15 sigmoid) reaches **97.65 ± 1.93 %** under the shared protocol
(paper: 98.8 %).

## Details per member

### Member 1 – Reproduction, Taguchi and RL
- Reproduction of the paper's protocol (70/15/15, 30 runs): **98.06 ± 1.51 %** test accuracy – 5 of 6 published metrics within one standard deviation.
- Real Taguchi L9 design (neurons × activation × alpha × learning rate) with S/N ratios: optimum 20 sigmoid neurons, alpha 0.1, lr 0.0003 → 97.79 % vs 97.47 % for the paper's setting (p = 0.47, not significant). The best of the full 81-combination grid reaches 97.93 %: L9 gets close with 9 runs instead of 81.
- RQ8 (optional): REINFORCE agent learns (mean reward 97.62 → 98.08 % from the first to the last 20 episodes) but does not beat random search.
- To do: translate the notebook to English.

### Member 2 – Deep ANN (Keras)
- 2 hidden layers (30, 15), ReLU, Dropout 0.414, SGD lr 0.00889, batch 16 (Random Search over learning rate and dropout).
- Notebook result: 98.72 ± 0.88 % over 30 runs **on one split**; 5-fold CV 97.52 ± 1.73 %.
- Shared protocol: 97.05 % – depth does not help on 569 patients (supports H4), but dropout makes it the most noise-resistant full-feature ANN.

### Member 3 – Gradient Boosting, XGBoost, ANN + Optuna
- Optuna (TPE): 2 layers (128, 64), ReLU, Adam, lr 3.0e-4, alpha 6.1e-6, batch 16.
- Notebook: 98.84 % on one 70/15/15 split (baseline 100 % on the same split – shows how optimistic one split is).
- Shared protocol: 97.75 %, the most stable ANN (std 1.63), but it loses the most accuracy under strong noise (−8.5 pts).

### Member 4 – AdaBoost and ensembles of ANNs
- AdaBoost: 10 attempts (A0–A9); best 500 stumps 97.72 %, 200 stumps 97.54 % (kept in the benchmark: almost the same accuracy, 2.5× faster).
- ANN ensembles: single ANN 97.61 %, 10 averaged ANNs 97.61 %, 10 bagged ANNs 97.72 % (notebook, 5 seeds).
- AdaBoost is the least robust tree model under noise (−12.3 pts at 1 std).

### Member 5 – Bagging and feature selection
- Bagging 100 trees 96.03 %.
- ANN on the 10 best features (ANOVA F): 93.46 % – **the only model significantly worse than the paper ANN** (−4.18 pts, Holm p = 0.003): the "se" and "worst" features carry information that the top-10 filter throws away.
- ANN without redundant features (|corr| > 0.95): 96.87 %, not significantly different from the full ANN → redundancy can be removed, but information cannot.

### Member 6 – Safa
- Shared evaluation function used for every model (`src/wdbc/evaluation.py`), corrected t-test + Holm.
- Random Forest (96.06 %) and **Stacking (98.17 %, best model, highest F1 97.49 % and recall 96.52 %)**.
- **Original contribution (RQ7)**: robustness-aware ANN trained on noisy/masked copies: best ANN on clean data (97.89 %), no clean cost (+0.24 pts, p = 0.63) – but no robustness gain either (H7b not supported, see `results_summary.md`).
- Group comparison of all members' models and XAI (SHAP + permutation importance).
