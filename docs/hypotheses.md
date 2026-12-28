# Research questions and hypotheses

Reference paper: Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021).
*Artificial neural network with Taguchi method for robust classification model to improve classification
accuracy of breast cancer.* PeerJ Computer Science, 7, e344.
The paper reports **98.8 % accuracy** for an ANN with one hidden layer of 15 sigmoid neurons (neuron count
chosen with the Taguchi method), on WDBC.

These are the research questions presented in Week 10. The last column says where each one is answered.
The verdicts are in [`results_summary.md`](results_summary.md).

| RQ | Question | Hypothesis | Answered in |
|---|---|---|---|
| **RQ1** Reproduction | Does the reported 98.8 % reproduce under a corrected protocol? | **H1**: the paper's ANN reaches about 96–98 %; 98.8 % is within run-to-run variation, not clearly above it. *Rejected if our mean ≥ 98.8 % with a 95 % CI entirely above 98 %.* | `results/tables/reproduction_h1.csv`; `notebooks/members/1_reproduction_taguchi_rl` |
| **RQ2** Optimization | Does Taguchi choose differently from Grid, Random Search, Optuna (and RL)? | **H2**: methods pick different settings but accuracy is nearly flat; a real Taguchi design reaches a similar score with the fewest trials. *Rejected if one method is significantly better.* | `notebooks/members/1_reproduction_taguchi_rl` (Taguchi L9, full grid, RL), `3_ann_optuna_gb_xgboost` (Optuna), `2_deep_ann_keras` (Random Search); `benchmark_summary.csv` |
| **RQ3** Protocol | Does the paper's 70/15/15 split still look best once evaluation is repeated? | **H3**: the split ratio has no significant effect; the spread between ratios is smaller than the spread between seeds. | `experiments/05_split_ratios.py` → `split_ratios_h3.csv`, `split_ratios.png` (added in Week 13) |
| **RQ4** Advanced ANN | How do architecture and regularisation affect accuracy and stability? | **H4**: deeper networks do not beat one hidden layer on 569 patients; regularisation reduces the spread. | `benchmark_summary.csv` (Keras deep + Dropout, Optuna 2-layer, ANN ensembles); `notebooks/members/2_deep_ann_keras` |
| **RQ5** Ensembles | Do tuned ensembles match the ANN, and does stacking help? | **H5**: RF, GB and XGBoost come within ~1 point of the ANN; stacking matches the best single model with lower variance. *Rejected if one side wins significantly (corrected t-test).* | `benchmark_summary.csv`, `significance_vs_paper.csv` |
| **RQ6** Explainable AI | Do ANN and tree-ensemble explanations agree? | **H6**: both rely mainly on size and shape features; *rejected if fewer than 3 of the top-5 features overlap or the rank correlation is near zero.* | `xai_h6.csv`, `xai_*.csv`, `xai_shap_global.png` |
| **RQ7** Robustness (**original contribution**) | Which models stay reliable with noisy, missing or scarce data, and can a robustness-aware ANN close the gap? | **H7a**: the ANN loses accuracy faster than tree ensembles. **H7b**: a robustness-aware ANN reduces this loss at a cost of at most 1 point on clean data. | `robustness_h7.csv`, `robustness_tests.csv`, `robustness_*.csv`, `robustness_curves.png` |
| RQ8 (optional) | Can reinforcement learning tune the ANN? | An RL agent (REINFORCE) learns to choose good settings but does not beat random search on a small search space. | `notebooks/members/1_reproduction_taguchi_rl` |

## Changes from the Week 10 plan (be ready to explain them)
- **Seeds**: the shared benchmark uses stratified 10-fold CV × **5 seeds = 50 test folds** (not 30 seeds) to keep the
  running time reasonable for 17 models; the reproduction notebook additionally runs 30 repeated splits of the paper's
  own protocol.
- **Robustness-aware ANN**: instead of *tuning* on perturbed validation data, we *train* on perturbed copies of the
  training patients (data augmentation, fixed settings: noise 0.3 std, 10 % masking, 5 copies). Same goal, simpler and
  without tuning on test results; a sensitivity analysis (noise 0.1 and 0.6) checks that the conclusion does not
  depend on the chosen setting.
- **Robustness levels** were widened (noise up to 1.0 std, missing up to 40 %) because the models barely moved at the
  planned levels (0.5 std, 30 %).
