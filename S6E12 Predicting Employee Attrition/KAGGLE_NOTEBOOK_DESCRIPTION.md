# Kaggle Notebook Description

## Title

S6E12 Predicting Employee Attrition | LightGBM, CatBoost, XGBoost Stacking

## Description

A reproducible final-training notebook for Kaggle Playground Series Season 6 Episode 12. It uses a five-fold OOF stacking pipeline with LightGBM, CatBoost, XGBoost, and a Logistic Regression meta-model. Fold-fitted preprocessing, fixed model parameters, GPU capability checks, and submission schema/ID/probability validation are included. The notebook writes `/kaggle/working/submission.csv` and does not submit automatically.

Recorded results: selection CV ROC-AUC 0.83526893; independent holdout ROC-AUC 0.83570856; first manual Kaggle Public ROC-AUC 0.83673 (Baseline v1, 2026-12-06). The Public score is not calculated by the notebook.
