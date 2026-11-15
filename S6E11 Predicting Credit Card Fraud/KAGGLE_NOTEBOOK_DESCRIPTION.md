# Two-Level Stacking Ensemble | Credit Card Fraud | S6E11

## Competition result

- Latest Kaggle leaderboard score: **0.94700**
- Best Kaggle leaderboard score: **0.94700**
- Submission version: **V3**

This leaderboard result is reported separately from the notebook's internal cross-validation metrics.

## Overview

This notebook builds a two-level stacking ensemble for the binary fraud-detection task in Kaggle Playground Series S6E11.

The training data contains 699,960 rows and 24 input features after removing the ID and target columns. The target is imbalanced: approximately 1.67% positive (`is_fraud = 1`) and 98.33% negative.

## Workflow

1. Load `train.csv`, `test.csv`, and `sample_submission.csv`.
2. Separate ID and target columns.
3. Identify 13 numerical, 5 categorical, and 6 boolean features.
4. Train four base models using stratified 5-fold cross-validation: LightGBM, XGBoost, CatBoost, and Logistic Regression.
5. Collect out-of-fold (OOF) predictions for training rows.
6. Average fold-model predictions for the test set.
7. Use the four prediction columns as Level-2 meta features.
8. Compare Logistic, Logistic L1, and Logistic L2 meta-model candidates.
9. Fit the selected meta model and generate `submission.csv`.

## Recorded base-model results

| Model | OOF ROC AUC | Five-fold runtime |
|---|---:|---:|
| LightGBM | 0.945943 | 3.58 min |
| XGBoost | 0.945572 | 3.63 min |
| CatBoost | 0.945420 | 28.71 min |
| Logistic Regression | 0.941867 | 0.73 min |

Recorded total notebook runtime: 37.29 minutes. CatBoost consumed 28.71 minutes, approximately 78.3% of base-model training time.

## Recorded meta-model comparison

| Model | Mean ROC AUC | Std |
|---|---:|---:|
| Logistic | 0.946691 | 0.001690 |
| Logistic L1 | 0.946681 | 0.001694 |
| Logistic L2 | 0.946691 | 0.001690 |

The original experiment selected Logistic Regression.

## Validation limitation

The base OOF predictions and second-level Meta CV use different fold assignments. Consequently, a meta-validation row may have been included in base-model training sets used to generate other meta-training rows. The recorded Meta CV result of 0.946691 may therefore be optimistic and must not be presented as a leakage-safe generalization estimate. Nested stacking validation is a planned improvement.

## Preprocessing note

Categorical levels are aligned using the combined train and test feature values. This is unsupervised/transductive preprocessing and does not use test target labels.

## Output

The notebook writes `submission.csv` to `/kaggle/working/`.

The Kaggle leaderboard score 0.94700 (V3) is the reported competition result, not the same quantity as the internal OOF or Meta CV metrics.
