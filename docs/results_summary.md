# Results summary and hypothesis verdicts

All numbers come from `results/tables/` (shared protocol: stratified 10-fold CV × 5 seeds = 50 test folds,
see [`protocol.md`](protocol.md)). Positive class = malignant. "pts" = percentage points.

## Verdicts at a glance

| Hypothesis | Verdict | Key evidence |
|---|---|---|
| **H1** – 98.8 % is optimistic | ✅ **Supported** | Paper ANN 97.65 ± 1.93 %, 95 % CI of the mean [97.45, 97.84] (entirely below 98.8 %); only 22 % of test folds reach 98.8 %. On the paper's own 70/15/15 protocol, 30 runs: 98.06 ± 1.51 % – 98.8 % is within one std. |
| **H2** – tuning methods pick different settings, accuracy is flat | ✅ **Supported** | Taguchi L9 (97.86 %), Optuna (97.75 %), Random Search Keras (97.05 %) and the paper's setting (97.65 %) are not significantly different (all Holm p = 1.0). L9 reaches within 0.14 pt of the best of the full 81-run grid with 9 runs. |
| **H3** – the split ratio does not matter | ✅ **Supported** | 50/25/25 → 97.53 %, 60/20/20 → 97.51 %, 70/15/15 → 97.29 %, 80/10/10 → 97.54 % (30 runs each). Kruskal–Wallis p = 0.98; spread between ratios 0.12 pt vs 1.39 pts between seeds. Smaller test sets only give noisier estimates (std 1.13 → 1.82). |
| **H4** – depth does not help; regularisation stabilises | ✅ **Supported (first part)** / 🟡 partly (second) | Deep Keras ANN 97.05 % and Optuna 2-layer 97.75 % vs 1-layer 97.65 % (n.s.). Dropout gives the smallest noise drop of the full-feature ANNs (−5.53 pts) but not a smaller fold-to-fold std (2.14). |
| **H5** – ensembles within ~1 pt of the ANN; stacking matches the best with lower variance | 🟡 **Partly supported** | No significant difference anywhere. Boosting (AdaBoost −0.11, XGB −0.71, GB −1.09) is within ~1 pt; RF (−1.58) and Bagging (−1.62) slightly more. Stacking is the best model (98.17 %, recall 96.52 %), with a std only slightly lower than the paper ANN's (1.81 vs 1.93). |
| **H6** – ANN and trees rely on the same size/shape features | 🟡 **Partly supported** | Part 1 ✅: size/shape features carry 70.6 % (ANN), 76.2 % (robust ANN), 90.9 % (RF), 77.0 % (XGB) of SHAP importance. Part 2 ❌: paper ANN vs trees top-5 overlap = 1/5; Spearman 0.75 with RF but 0.25 with XGB. The robust ANN is closer to the trees (overlap 3/5 with RF). |
| **H7a** – the ANN degrades faster than tree ensembles | ❌ **Rejected (opposite)** | Noise 1 std: paper ANN −6.37 pts vs RF −7.39, XGB −10.69 (p = 0.019 before Holm), AdaBoost −12.27, GB −15.15. 25 % training data: ANN −0.25 vs RF −1.72, XGB −2.95. Missing values: ANN −2.11 vs RF −1.65 (similar), XGB −3.48. |
| **H7b** – the robustness-aware ANN reduces the loss at ≤ 1 pt clean cost | 🟡 **Not supported** (no cost, no gain) | Clean accuracy +0.24 pt (p = 0.63): no cost, it is even the best ANN. But accuracy drop under noise −6.96 vs −6.37 (p = 0.52) and missing −2.18 vs −2.11 (p = 0.92): no gain. Small recall gain under noise (drop −5.08 vs −5.66). Same conclusion for training noise 0.1 and 0.6 (sensitivity analysis). |
| H8 (optional) – RL learns but does not beat random search | ✅ **Supported** | REINFORCE mean reward 97.62 → 98.08 % (first vs last 20 episodes), random search 97.52 %; final choice not better than random search. |

## What we can say in one minute
1. The paper's ANN is **good but not 98.8 %-good**: under a rigorous protocol it reaches 97.65 %. The published number comes from one favourable split.
2. **Everything ends up between 96 and 98 %**, and no model is significantly better than the paper's simple ANN. WDBC is small and almost linearly separable – Logistic Regression reaches 98.03 %.
3. **Stacking is the best model** (98.17 %, best recall 96.52 % and best F1), and one of the most stable models under missing values (−1.62 pts at 40 %).
4. **Our robustness-aware ANN** is the best ANN on clean data with no cost, but data augmentation did not make it more robust than the paper's ANN – which was already more robust than the boosted trees.
5. **Feature selection must be done carefully**: removing redundant features is harmless, keeping only 10 features is the only significantly worse model (−4.18 pts).
6. **Explanations**: all models look at tumour size and shape, but they do not agree on *which* size/shape feature; with highly correlated features (radius ≈ perimeter ≈ area, r > 0.98) the ranking of individual features is not reliable.

## Error analysis (XAI, local)
The test patient the ANN misses worst (`xai_local_patient.png`) is a malignant tumour with *benign-looking* values:
radius_mean 13.4 (benign mean 12.1, malignant mean 17.5), smoothness_worst 0.109 (below the benign mean 0.125),
concave_points_mean 0.020 (benign mean 0.026). Every feature pushes towards "benign" → P(malignant) = 0.05.
No model can catch such a case from these 30 features alone: it is a limit of the data, not of the network.

## Limitations
- **Small dataset** (569 patients, one hospital, 1990s images): results may not transfer to other populations or imaging devices.
- **Many models, few patients**: with 50 correlated folds, differences below ~1 pt cannot be detected (low statistical power).
- **Simulated perturbations**: Gaussian noise and random (MCAR) missing values are simplifications; real measurement errors are probably correlated and not random.
- **Robust ANN settings were fixed a priori** (noise 0.3, 10 % masking, 5 copies); only two alternatives were tested.
- **XAI on one 70/30 split**; SHAP rankings of correlated features are unstable; Kernel SHAP is approximate.
- Member notebooks used different development protocols (one split, 5-fold, 30 runs): their own numbers are not comparable – only the shared-protocol numbers are.
- Tuning was done on member notebooks' splits, not inside nested CV, so the tuned models may still be slightly optimistic.

## Future work
- Validate on an external dataset (e.g. other breast cancer cohorts or images) and with nested cross-validation for all tuning.
- Robustness-aware training with realistic, feature-specific noise, or tuning the augmentation on perturbed validation data (the original Week 10 idea).
- Cost-sensitive training / decision threshold chosen to maximise malignant recall (a missed cancer costs more than a false alarm).
- Probability calibration and uncertainty (e.g. deep ensembles) so that doubtful cases are sent to a doctor.
- Group-level XAI (explain correlated feature groups together instead of single features) and stability of explanations across seeds.
