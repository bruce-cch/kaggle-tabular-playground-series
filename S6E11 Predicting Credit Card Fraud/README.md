# Kaggle Tabular Playground Series — S6E11: Predicting Credit Card Fraud

A binary-classification project using a two-level stacking ensemble for Kaggle's **Predicting Credit Card Fraud** competition (Playground Series S6E11).

## Competition result

| Item | Result |
|---|---:|
| Latest Kaggle leaderboard score | **0.94700** |
| Best Kaggle leaderboard score | **0.94700** |
| Submission version | V3 |
| Daily submissions used at the time recorded | 0 / 10 |
| Internal base-model OOF AUC — LightGBM | 0.945943 |
| Internal base-model OOF AUC — XGBoost | 0.945572 |
| Internal base-model OOF AUC — CatBoost | 0.945420 |
| Internal base-model OOF AUC — Logistic Regression | 0.941867 |
| Original Meta CV AUC | 0.946691 ± 0.001690 |

**Important distinction:** the Kaggle leaderboard score (0.94700, V3) and the notebook's cross-validation metrics are different evaluation results. Do not describe the leaderboard score as the OOF or Meta CV score. The score is the user-reported result at the time this README was updated; it may change with later submissions or leaderboard updates.

## Project status and validation caveat

- Experiment: Two-Level Stacking v1.0
- Train rows: 699,960
- Test rows: 299,984
- Feature count: 24 (excluding ID and target)
- Base models: LightGBM, XGBoost, CatBoost, Logistic Regression
- Meta-model candidates: Logistic, Logistic L1, Logistic L2
- Selected meta model in the recorded experiment: Logistic Regression
- Recorded total notebook runtime: 37.29 minutes

> **Validation caveat:** The recorded Meta CV score (0.946691) is not yet a leakage-safe estimate. First-level OOF predictions were generated using one 5-fold split, while second-level Meta CV used a different split. A meta-validation row may therefore have influenced base models used to generate meta-training features. A nested stacking evaluation is needed before treating the Meta CV result as an unbiased generalization estimate.

## Architecture

```text
Train data
    |
Stratified 5-Fold CV
    |
    +-- LightGBM --------- OOF probability ---+
    +-- XGBoost ---------- OOF probability ---+
    +-- CatBoost --------- OOF probability ---+--> 4 meta features
    +-- Logistic --------- OOF probability ---+          |
                                                        v
                                             Logistic Regression
                                                  Meta Model
                                                        |
                                               Test probability
                                                        |
                                                submission.csv
```

Each base model produces an out-of-fold probability for every training row. For test data, predictions from the five fold-trained models are averaged. The four prediction columns form the Level-2 meta features.

## Dataset observations

| Item | Observed value |
|---|---:|
| Train shape | 699,960 × 26 |
| Test shape | 299,984 × 25 |
| Sample submission shape | 299,984 × 2 |
| Target | `is_fraud` |
| ID | `id` |
| Numerical features | 13 |
| Categorical features | 5 |
| Boolean features | 6 |
| Positive class proportion | 1.67% |
| Negative class proportion | 98.33% |

The target is highly imbalanced. The experiment uses stratified folds, probability predictions, and ROC AUC for internal validation.

The notebook does not yet contain a complete missing-value, category-cardinality, duplicate-row, feature-distribution, or ID/target relationship study. These are not claimed as completed.

## Base models and recorded runtime

| Base model | OOF ROC AUC | Five-fold runtime |
|---|---:|---:|
| LightGBM | 0.945943 | 3.58 min |
| XGBoost | 0.945572 | 3.63 min |
| CatBoost | 0.945420 | 28.71 min |
| Logistic Regression | 0.941867 | 0.73 min |

The base models took 36.65 minutes in total. CatBoost accounted for approximately 78.3% of that time. This makes CatBoost a key candidate for ablation: compare the full ensemble against a version without CatBoost and measure both score and runtime.

## Meta-model comparison

| Candidate | Mean ROC AUC | Standard deviation |
|---|---:|---:|
| Logistic | 0.946691 | 0.001690 |
| Logistic L1 | 0.946681 | 0.001694 |
| Logistic L2 | 0.946691 | 0.001690 |

The original experiment selected Logistic Regression. These values describe the original Meta CV experiment and carry the validation caveat above.

## Preprocessing

- Numerical columns: median imputation; standard scaling for Logistic Regression.
- Categorical columns: most-frequent imputation and one-hot encoding for XGBoost and Logistic Regression.
- LightGBM and CatBoost use native categorical handling.
- Boolean columns are converted to `int8`.
- Categorical levels are aligned using combined train and test feature values. This is unsupervised/transductive preprocessing; test target labels are not used.

## Repository structure

This competition is one project under a broader Tabular Playground Series portfolio:

```text
Tabular-Playground-Series/
├── README.md
├── .gitignore
├── S6E09/
│   ├── README.md
│   ├── notebooks/
│   ├── src/
│   └── docs/
├── S6E10/
│   ├── README.md
│   ├── notebooks/
│   ├── src/
│   └── docs/
└── S6E11-Predicting-Credit-Card-Fraud/
    ├── README.md
    ├── KAGGLE_NOTEBOOK_DESCRIPTION.md
    ├── PUBLICATION_CHECKLIST.md
    ├── notebooks/
    │   └── playground-s6e11-stacking.ipynb
    ├── src/
    │   └── playground_s6e11_stacking.py
    └── docs/
        └── EXPERIMENT_ANALYSIS.md
```

Keep each competition's code, findings, and results in its own folder. The parent README should act as the portfolio index.

## Run

Run the notebook in Kaggle with the S6E11 competition data attached. It expects `train.csv`, `test.csv`, and `sample_submission.csv` in the competition input directory and writes `submission.csv` under `/kaggle/working/`.

The exported Python file is a plain-text code reference. The Kaggle notebook is the primary executable artifact because it uses Kaggle's mounted competition-data paths.

## Roadmap

1. v1.0 — Preserve the original four-model stacking experiment and recorded results.
2. v1.1 — Implement nested stacking validation to remove the second-level validation leakage risk.
3. v1.2 — Run ablation experiments, especially removing CatBoost, and compare AUC against runtime.
4. v1.3 — Record package versions, hardware, leaderboard history, and reproducibility details.

## Reproducibility

Metrics and runtimes are the recorded outputs from the supplied notebook; they have not been independently rerun for this publication package. The Kaggle score 0.94700 (V3) is the score supplied by the project owner. No claim is made that this is the final private leaderboard score.
