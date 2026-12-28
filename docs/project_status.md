# Week 13 – final validation checklist

Status of every item the professor asked for, checked against the team's final notebooks (28 Dec 2026).
✅ done · 🟡 done but needs a fix · ❌ still to do

## A. The 10 presentation points

| # | Point | Status | Where / what is left |
|---|---|---|---|
| 1 | Research problem and reference paper | ✅ | Week 10 deck; `docs/hypotheses.md` |
| 2 | Reproduced methodology and results | ✅ | `members/1_reproduction_taguchi_rl` (98.06 ± 1.51 % on the paper's protocol) + `reproduction_h1.csv` (shared protocol) |
| 3 | Research questions and hypotheses | ✅ | `docs/hypotheses.md` (RQ1–RQ7 + optional RQ8); RQ3 was the only one never tested → added `05_split_ratios.py` |
| 4 | ANN and ensemble approaches | ✅ | 9 ANN variants + 7 ensembles/references, all in `src/wdbc/models.py` |
| 5 | Improvements and original contribution | ✅ | Robustness-aware ANN (RQ7), `02_Robustness_Aware_ANN.ipynb`, `03_robustness.py` |
| 6 | Experimental protocols and evaluation | ✅ | `docs/protocol.md`, `src/wdbc/evaluation.py` |
| 7 | Comparative results and robustness | ✅ | `benchmark_summary.csv`, `significance_vs_paper.csv`, `robustness_*.csv` |
| 8 | XAI findings | ✅ | `xai_*.csv`, `xai_shap_global.png`, `xai_local_patient.png` |
| 9 | Reinforcement learning (optional) | ✅ | REINFORCE agent in `members/1_reproduction_taguchi_rl` |
| 10 | Critical discussion, limitations, future work | ❌ | Draft list in `docs/results_summary.md` → must go into the report and the last slides |

## B. Deliverables

| # | Deliverable | Status | What is left |
|---|---|---|---|
| 1 | Scientific research report (PDF, English) | ❌ | Write it from `docs/results_summary.md` + figures in `results/figures` |
| 2 | Complete documented source code | ✅ | `src/`, `experiments/`, `notebooks/`, `configs/` |
| 3 | Final presentation (English) | ❌ | Update the Week 10 deck with the final results (one slide per point of section A) |
| 4 | Git repository + README | 🟡 | This repo is ready: create the GitHub repo and push (commands in the README) |
| 5 | Experimental results and supporting materials | ✅ | `results/tables`, `results/figures`, `configs/experiment.json`, `data/` |

## C. Problems found in the notebooks (fix before the defence)

| Notebook | Problem | Fix |
|---|---|---|
| `members/1_reproduction_taguchi_rl` (Narimene) | Written **in French** (markdown and plot labels); the deliverables must be in English | Translate the markdown cells and labels (the code itself does not change) |
| `members/4_adaboost_ann_ensembles` (Rabii) | The uploaded version **had never been run** (0 outputs) | Executed version included here; the member must check the outputs and update the text of the "kept / pending" decisions |
| `members/3_ann_optuna_gb_xgboost/ANN_Optuna` (Rayen) | Claims 98.84 % from **one** 70/15/15 split (baseline 100 %): optimistic | In the defence, quote the shared-protocol result from `benchmark_summary.csv` instead |
| `members/2_deep_ann_keras` (Mariem) | 98.72 % from 30 runs on **one** split; text mentions lr 0.01 in one place and 0.1 in another | Quote the shared-protocol result; fix the learning-rate sentence |
| `00_final_comparison_robustness_xai/01_RandomForest_Stacking_Comparison` (Safa) | Interpretation point 5 still describes the old tuned-RF numbers (Colab run gave recall 93.81 %) | Update the sentence with the Colab numbers |
| `archive_week11/Week11_AdaBoost` and `Week11_Reproduction` | Not (fully) executed | Kept only as history; not used for any result |

## D. Before the defence (everyone)
- Each member must be able to explain **every** part, not only their own: read `docs/results_summary.md` together.
- Functional demo: `python experiments/run_all.py --fast` (≈ 10 min) or open a final notebook in Colab and run it.
- Agree on one number per model: always quote the **shared-protocol** numbers (50 folds) in the report and slides;
  single-split numbers from member notebooks are development results only.
