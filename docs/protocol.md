# Experimental protocol

Every number in `results/` comes from the protocol below, implemented once in `src/wdbc/evaluation.py`
and used for every model. This is what makes the comparison fair: same patients, same folds, same metrics.

## Data
- **WDBC** (UCI id 17): 569 patients, 30 features (10 nucleus measurements × mean / standard error / worst),
  357 benign (62.7 %) and 212 malignant (37.3 %). No missing values, no duplicates.
- The `id` column is removed. Target: **malignant = 1** (positive class), benign = 0.
- Note: the reference paper uses *benign* as its positive class, so its "sensitivity" and "specificity"
  are swapped with respect to ours. We report malignant recall because a missed cancer (false negative)
  is the most serious error.

## Validation
- **Stratified 10-fold cross-validation repeated with 5 seeds (0, 1, 2, 3, 4) = 50 test folds per model.**
  Stratified = every fold keeps the 63 / 37 class ratio.
- In each fold, a fresh copy of the model is trained on 9/10 of the patients and tested on the remaining 1/10.
- **No data leakage**: imputation, scaling, feature selection (top-10, decorrelation) and data augmentation
  (robust ANN) are inside scikit-learn pipelines and are learned on the training fold only.
- Results are reported as **mean ± standard deviation over the 50 test folds**.

## Metrics
accuracy, precision, recall (malignant), specificity (benign recall), F1, ROC-AUC, PR-AUC (average precision),
training time.

## Statistical tests
- **Corrected repeated k-fold t-test** (Nadeau & Bengio, 2003). The 50 fold scores are not independent
  (training sets overlap), so the variance is inflated: `t = mean(d) / sqrt((1/n + 1/(k-1)) · var(d))`,
  with *d* the paired fold differences, *n* = 50, *k* = 10, df = n − 1.
- **Holm correction** when several models are compared with the same reference (controls false discoveries).
- Reference model for the tests: the paper's ANN (1 hidden layer × 15 sigmoid neurons).

## Robustness (RQ7)
Models are trained on the clean training fold and tested on damaged copies of the test fold.
The damage is generated once per fold with the seed `1000 × seed + fold`, so **every model receives exactly
the same damaged patients**.
- **Gaussian noise**: `x + ε · level · σ_train`, levels 0, 0.1, 0.25, 0.5, 0.75, 1.0 (in training standard deviations).
- **Missing values** (MCAR): 0, 5, 10, 20, 30, 40 % of the test values deleted, then mean-imputed (training mean).
- **Scarce training data**: the model is trained on 25, 50, 75 or 100 % of the training fold (stratified).

## Explainability (RQ6)
One stratified 70 / 30 split (seed 0): models trained on 398 patients, explained on 171 test patients.
- Permutation importance (drop in ROC-AUC, 20 repeats).
- SHAP: Kernel SHAP for the ANNs (50 background patients, 1,000 samples per patient), TreeSHAP for the trees.
- Agreement between models: top-5 overlap and Spearman rank correlation of the SHAP importances.

## Configuration
All settings are in `configs/experiment.json`. `--fast` mode (1 seed, 5 folds) only checks that the code runs.
