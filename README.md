# ANN, Ensembles, Robustness and XAI for Breast Cancer Diagnosis (WDBC)

**Machine Learning project 1 – ESPRIT, class 4CCE8 (team of 6), 2026.**
Reproduction and extension of:

> Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021).
> *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer.*
> PeerJ Computer Science, 7, e344.

The paper reports **98.8 %** accuracy for a 1-hidden-layer ANN (15 sigmoid neurons) on the Wisconsin Diagnostic
Breast Cancer dataset. We (1) reproduce it under a rigorous protocol, (2) compare it with 8 other ANN designs
(one per team member) and 7 ensemble / reference models, (3) propose a **robustness-aware ANN** and test every model
under noisy, missing and scarce data (our original contribution), and (4) explain the models with SHAP and
permutation importance.

## Main results (stratified 10-fold CV × 5 seeds = 50 test folds, same folds for every model)

| Model | Family | Member | Accuracy (%) | Malignant recall (%) | ROC-AUC (%) | Accuracy drop, noise 1 std (pts) |
|---|---|---|---|---|---|---|
| **Stacking (ANN + RF + XGB + SVM)** | Stacking | Safa | **98.17 ± 1.81** | **96.52 ± 4.13** | 99.55 | −6.76 |
| Logistic Regression | Reference | Safa | 98.03 ± 1.83 | 96.43 ± 4.70 | 99.53 | −7.14 |
| **Robust ANN (ours)** | ANN | Safa | **97.89 ± 1.70** | 96.14 ± 4.00 | 99.47 | −6.96 |
| ANN Taguchi L9 / RL | ANN | Narimene | 97.86 ± 2.01 | 95.51 ± 5.32 | 99.51 | −5.94 |
| SVM (RBF) | Reference | Safa | 97.79 ± 1.73 | 96.14 ± 4.32 | 99.59 | −8.76 |
| ANN Optuna (128, 64) | ANN | Rayen | 97.75 ± 1.63 | 95.65 ± 3.92 | 99.37 | −8.51 |
| 10 bagged ANNs | ANN ensemble | Rabii | 97.72 ± 1.82 | 96.33 ± 3.94 | 99.55 | −6.47 |
| ANN 1 × 15 (paper) | ANN | Narimene | 97.65 ± 1.93 | 95.87 ± 4.61 | 99.53 | −6.37 |
| 10 ANNs averaged | ANN ensemble | Rabii | 97.61 ± 1.87 | 95.96 ± 4.43 | 99.54 | −6.96 |
| AdaBoost (200 stumps) | Tree ensemble | Rabii | 97.54 ± 1.91 | 95.19 ± 4.62 | 99.50 | −12.27 |
| ANN deep + Dropout (Keras) | ANN | Mariem | 97.05 ± 2.14 | 95.50 ± 4.72 | 99.48 | −5.53 |
| XGBoost (tuned) | Tree ensemble | Rayen | 96.94 ± 2.21 | 94.44 ± 4.92 | 99.36 | −10.69 |
| ANN decorrelated features | ANN | Amine | 96.87 ± 2.25 | 94.83 ± 5.64 | 99.40 | −8.79 |
| Gradient Boosting | Tree ensemble | Rayen | 96.56 ± 2.35 | 94.36 ± 4.64 | 99.16 | −15.15 |
| Random Forest | Tree ensemble | Safa | 96.06 ± 2.20 | 93.32 ± 4.34 | 99.08 | −7.39 |
| Bagging (100 trees) | Tree ensemble | Amine | 96.03 ± 2.86 | 93.43 ± 5.84 | 98.86 | −11.08 |
| ANN top-10 features | ANN | Amine | 93.46 ± 2.99 | 91.73 ± 5.80 | 98.57 | −3.80 |

Key findings (details and hypothesis verdicts in [`docs/results_summary.md`](docs/results_summary.md)):
- **Reproduction (H1 supported)**: the paper's ANN reaches 97.65 % (95 % CI [97.45, 97.84]); 98.8 % is reached in only
  22 % of the test folds, so the published figure is optimistic but within run-to-run variation.
- **No model is significantly better than the paper's ANN** (corrected t-test + Holm). Only the ANN on 10 features is
  significantly worse (−4.18 pts, p = 0.003). Stacking is the best model overall and has the best recall.
- **Robustness**: ANNs lose *less* accuracy under noise than boosted trees (XGBoost, AdaBoost, GB); the
  robustness-aware ANN costs nothing on clean data but does not reduce the drop further.
- **XAI**: every model relies mostly on size/shape features (radius, perimeter, area, concavity), but the ANN and
  the trees rank individual features differently.

## Start here

Open **[`notebooks/00_Final_Project_Notebook.ipynb`](notebooks/00_Final_Project_Notebook.ipynb)**: it presents every
member's work, the best result of each, the final comparison, robustness, XAI, the results we retain, and a live demo.

## Repository structure

```
├── data/                    WDBC data (wdbc.data) and its description (wdbc.names)
├── configs/experiment.json  every setting: seeds, folds, robustness levels, robust-ANN and XAI settings
├── src/wdbc/                shared, documented code
│   ├── data.py              loading (ID removed, malignant = 1)
│   ├── models.py            all 17 final models (+ CorrFilter, RobustANN, KerasANN) and their origin
│   ├── evaluation.py        shared protocol, 7 metrics, corrected t-test, Holm, confidence interval
│   ├── robustness.py        noise / missing values / scarce data experiment
│   └── xai.py               permutation importance, SHAP, agreement between models
├── experiments/             scripts that produce everything in results/
│   ├── 01_eda.py            02_benchmark.py   03_robustness.py   04_xai.py   05_split_ratios.py
│   └── run_all.py           runs them all (add --fast for a quick check)
├── notebooks/
│   ├── 00_Final_Project_Notebook.ipynb      ← common notebook: everyone's work + final decision + demo
│   ├── 00_final_comparison_robustness_xai/   final notebooks: RF + stacking + comparison, robust ANN, group comparison + XAI
│   ├── members/             each member's final notebook (best version of their ANN / ensemble)
│   └── archive_week11/      earlier versions, kept for history only
├── results/
│   ├── tables/              CSV results (fold-level and summaries)
│   └── figures/             all plots used in the report and slides
└── docs/                    protocol, hypotheses, results summary, contributions, Week 13 checklist
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/<your-account>/wdbc-ann-ensemble-xai.git
cd wdbc-ann-ensemble-xai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bash
python experiments/run_all.py --fast   # ~10 min: checks that everything works (results in results/fast/, not for reporting)
python experiments/run_all.py          # full run, ~60 min on a 2-core laptop: regenerates results/tables and results/figures
```

Each script can also be run alone, e.g. `python experiments/03_robustness.py`.
The notebooks run in Jupyter or Google Colab (upload `data/wdbc.data` next to the notebook, or let them download
the data with `ucimlrepo`).

## Reproducibility

- All random seeds are fixed (`configs/experiment.json`; model seeds in `src/wdbc/models.py`).
- All preprocessing is inside scikit-learn pipelines, learned on the training folds only (no leakage).
- Every model is evaluated on exactly the same folds and, in robustness tests, on exactly the same damaged patients.
- Fold-level results are saved (`benchmark_folds.csv`, `robustness_folds.csv`) so every statistic can be recomputed.
- Small differences (≤ 0.1 pt) can appear for the Keras model between TensorFlow versions or CPU/GPU.

## Dataset

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B — 569 patients, 30 features, 357 benign / 212 malignant.

## Team

| Member | Part of the project |
|---|---|
| **Narimene** | Reproduction of the paper, Taguchi L9 + S/N ratio, reinforcement learning (REINFORCE) |
| **Mariem** | Deep ANN with Keras (2 hidden layers + Dropout), Random Search, BatchNorm, SHAP |
| **Rayen** | Gradient Boosting, XGBoost, ANN tuned with Optuna |
| **Rabii** | AdaBoost, ensembles of ANNs (10 averaged / 10 bagged) |
| **Amine** | Bagging, ANN with feature selection (top-10 / decorrelated features) |
| **Safa** | Shared evaluation protocol, Random Forest, Stacking, robustness-aware ANN (original contribution), group comparison, XAI |

Each member's best model and result: [`docs/contributions.md`](docs/contributions.md).

## License

MIT (code). The WDBC dataset is distributed by the UCI repository under CC BY 4.0.
