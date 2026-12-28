# Notebooks

**Start here: [`00_Final_Project_Notebook.ipynb`](00_Final_Project_Notebook.ipynb)** – the team's common notebook:
one section per member (what they did, best version, result, what we retain), the final comparison of all models
under the same protocol, robustness, XAI, the final decision on the results we keep, and a live demo.
It reads the saved results in `results/` (runs in ~20 s); set `RUN_EXPERIMENTS = True` to recompute everything.

## All notebooks

| Folder | Notebook | What it contains | Best result inside |
|---|---|---|---|
| `00_final_comparison_robustness_xai/` (Safa) | `01_RandomForest_Stacking_Comparison.ipynb` | EDA, shared evaluation function, Random Forest, Stacking, comparison of all Week 11 models | Stacking 98.17 % |
| | `02_Robustness_Aware_ANN.ipynb` | Original contribution (RQ7): robust ANN, noise / missing / scarce-data curves, H7 tests | Robust ANN 97.89 %, no clean cost |
| | `03_Group_Comparison_XAI.ipynb` | Every member's final model under the shared protocol + robustness check + SHAP / permutation importance (H6) | see `results/` |
| `members/1_reproduction_taguchi_rl/` (Narimene) | `Reproduction_Taguchi_RL.ipynb` | Reproduction of the paper (30 runs), Taguchi L9 + S/N, full grid, RL (REINFORCE) | 98.06 ± 1.51 % on the paper's protocol (⚠️ in French – to translate) |
| `members/2_deep_ann_keras/` (Mariem) | `Deep_ANN_Keras_30_Simulations.ipynb` | Keras 2-layer ANN, step-by-step tuning, Random Search, BatchNorm, batch size, noise test, SHAP | 98.33 ± 0.66 % (Step 5) and 98.72 ± 0.88 % (Random Search), 30 runs on one split |
| `members/3_ann_optuna_gb_xgboost/` (Rayen) | `ANN_Optuna.ipynb`, `GradientBoosting_XGBoost.ipynb` | ANN tuned with Optuna; Gradient Boosting and XGBoost tuning | 98.84 % (one split) |
| `members/4_adaboost_ann_ensembles/` (Rabii) | `AdaBoost_ANN_Ensembles.ipynb` (+ `outputs/`) | AdaBoost attempts A0–A9, single ANN vs 10 averaged vs 10 bagged ANNs, robustness, importance | AdaBoost 500 stumps 97.72 %, 10 bagged ANNs 97.72 % |
| `members/5_bagging_feature_selection/` (Amine) | `Bagging.ipynb`, `ANN_Feature_Selection.ipynb` | Bagging; ANN on top-10 features and on decorrelated features | ANN decorrelated 96.87 % (shared protocol) |
| `archive_week11/` | `Week11_Reproduction.ipynb`, `Week11_AdaBoost.ipynb` | Earlier versions, not fully executed – history only | – |

Notes
- Results inside member notebooks were obtained with each member's development protocol (one split, 5-fold CV,
  or 30 runs). **For the report and the slides, use the shared-protocol numbers** in `results/tables/benchmark_summary.csv`.
- The AdaBoost notebook was executed with the data read from a local `wdbc.data` file instead of `ucimlrepo`
  (cell 1 and 2); put `data/wdbc.data` next to it, or restore the `ucimlrepo` lines to download it.
- Notebooks were written for Google Colab: upload `data/wdbc.data` when a notebook asks for it.
