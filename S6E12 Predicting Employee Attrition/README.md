# Predicting Employee Attrition ? Kaggle Playground Series S6E12

A binary-classification project for Kaggle Playground Series Season 6 Episode 12. The selected solution uses a two-level stacking ensemble and records local development/holdout results separately from its first Kaggle Public leaderboard submission.

## Competition overview

- Competition: [Playground Series S6E12 ? Predicting Employee Attrition](https://www.kaggle.com/competitions/playground-series-s6e12/overview)
- Target: `attrition` (`Yes` is the positive class)
- Identifier: `id` (retained for output alignment and excluded from predictors)
- Evaluation metric recorded for the public result: ROC-AUC

## Dataset summary

| Dataset fact | Value |
|---|---:|
| Training rows | 699,689 |
| Test rows | 299,867 |
| Predictors after excluding ID and target | 27 |
| Numeric predictors | 17 |
| Categorical or ordinal predictors | 10 |
| Positive label | `Yes` |
| Positive rate | 17.7918% |

## Selected modeling approach

The selected architecture is a probability-level stack:

```text
Level 1: LightGBM + CatBoost + XGBoost
                         ? three OOF probability features
Level 2: Logistic Regression (C = 0.1)
                         ?
              test attrition probability
```

Numeric and categorical preprocessing is fitted within each applicable training fold. LightGBM and XGBoost use fold-fitted one-hot encoding; CatBoost uses native categorical features. The `id` column is never used as a model feature. Exact selected parameters and the validation protocol are documented in [Methodology and Results](docs/METHODOLOGY_AND_RESULTS.md).

## Validation and performance

The architecture was selected using development-only cross-validation and evaluated once on an untouched stratified holdout. The selected stack and strongest individual candidate are shown separately below.

| Selected Stacking metric | Development selection CV | Independent holdout |
|---|---:|---:|
| ROC-AUC | 0.83526893 | 0.83570856 |
| Average Precision | 0.54144081 | 0.54080521 |
| Log Loss | 0.36047060 | 0.36053685 |

XGBoost's independent holdout results were ROC-AUC 0.83565098, Average Precision 0.54008882, and Log Loss 0.35115438. The stack's small ROC-AUC difference from XGBoost does not establish statistical superiority.

### First Kaggle submission ? Baseline v1

- Date: 2026-12-06
- Model: LightGBM + CatBoost + XGBoost ? Logistic Regression (`C=0.1`)
- Public leaderboard ROC-AUC: **0.83673**

The Public score came from the first manual Kaggle submission. It is distinct from both development selection CV and the independent holdout; the notebook does not calculate or submit this leaderboard score.

## Reproducibility

Open `notebooks/s6e12_predicting_employee_attrition_public.ipynb` in Kaggle, attach the S6E12 competition data, enable the GPU accelerator, and run the notebook from top to bottom. The notebook is self-contained, uses no local Windows paths or separate project package, checks model/GPU dependencies, and writes a schema-validated `/kaggle/working/submission.csv`. It does not submit the file automatically.

The final experiment used a 20% stratified holdout (seed 42), 3-fold development tuning and meta-selection, and 5-fold full-training OOF generation (`random_state=7042`). Recorded package versions and additional configuration notes are in the methodology document.

## Limitations and future work

- Selection used a bounded search and one development/holdout partition; results do not establish a global optimum.
- The single holdout and one public submission do not provide a significance test or repeated-sampling uncertainty estimate.
- Public leaderboard and holdout rows differ; their score difference is descriptive only.
- Future work could assess repeated seeds, calibration, and performance stability before changing the selected architecture.

## Project files

- [Public Kaggle notebook](notebooks/s6e12_predicting_employee_attrition_public.ipynb) ? prepared for manual review and publication; not yet published on Kaggle.
- [Methodology and results](docs/METHODOLOGY_AND_RESULTS.md)
- [Kaggle notebook description](KAGGLE_NOTEBOOK_DESCRIPTION.md)
