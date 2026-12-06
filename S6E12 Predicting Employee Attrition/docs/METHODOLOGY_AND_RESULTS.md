# S6E12 Methodology and Results

## Data and target

The training set contains 699,689 rows and the test set contains 299,867 rows. After removing `id` and `attrition`, the model uses 27 predictors: 17 numeric and 10 categorical/ordinal. `attrition=Yes` is the positive class, with an observed training prevalence of approximately 17.7918%. The identifier is retained only for alignment and submission construction.

ROC-AUC is the reported Kaggle Public metric. Average Precision and Log Loss supplement local evaluation.

## Validation design

- A reproducible stratified 80/20 development/holdout split uses seed 42.
- Level-1 configurations are selected on 3-fold stratified development CV.
- OOF predictions and meta-model candidates are evaluated on 3-fold development meta-selection CV.
- The selected architecture is evaluated once on the untouched holdout.
- Final training creates one OOF prediction per training row with 5-fold StratifiedKFold, shuffle enabled, and `random_state=7042` (seed 42 plus 7000).
- The final Level-2 model is fit on the selected Level-1 OOF columns. Each selected Level-1 model is then refit on all training rows to predict the test set.

All learned one-hot encoders and imputers are fitted inside their training fold. CatBoost categorical values are converted from the fold's training representation and passed as native categorical features.

## Selected architecture and parameters

The values below are the selected parameters from the recorded final model configuration. Per-fold random seeds are supplied by the final fitting procedure.

### LightGBM

- `n_estimators=400`
- `learning_rate=0.035`
- `num_leaves=31`
- `min_child_samples=40`
- `reg_lambda=1.0`
- `n_jobs=4`
- Source defaults: binary objective, verbosity -1; fold-specific `random_state`.
- Preprocessing: median imputation for numeric values and most-frequent imputation plus unknown-safe one-hot encoding for categorical values.

### CatBoost

- `iterations=350`
- `learning_rate=0.05`
- `depth=8`
- `l2_leaf_reg=7.0`
- `task_type=GPU`, `devices=0`, `thread_count=4`
- Source defaults: `verbose=False`, `allow_writing_files=False`; fold-specific `random_seed`.
- Preprocessing: native categorical handling; categorical values are represented as strings, with missing values mapped to a reserved token.

### XGBoost

- `n_estimators=400`
- `max_depth=5`
- `learning_rate=0.035`
- `min_child_weight=10`
- `subsample=0.9`
- `colsample_bytree=0.85`
- `reg_lambda=2.0`
- `tree_method=hist`, `device=cuda:0`, `n_jobs=4`
- Source defaults: `eval_metric=logloss`, verbosity 0; fold-specific `random_state`.
- Preprocessing: median numeric imputation and most-frequent imputation plus unknown-safe one-hot encoding for categorical values.

### Level-2 Logistic Regression

- `C=0.1`, `solver=lbfgs`, `max_iter=1200`, `random_state=42`
- StandardScaler is fitted on the OOF meta-feature matrix before Logistic Regression.

The public notebook checks that GPU hardware, CatBoost GPU support, and an XGBoost CUDA build are available. It does not silently replace the recorded GPU parameters with CPU settings.

## Local performance

| Selected Stacking metric | Development selection CV | Independent holdout |
|---|---:|---:|
| ROC-AUC | 0.83526893 | 0.83570856 |
| Average Precision | 0.54144081 | 0.54080521 |
| Log Loss | 0.36047060 | 0.36053685 |

XGBoost was the strongest individual model by the recorded development selection result. On the independent holdout it scored:

| XGBoost holdout metric | Score |
|---|---:|
| ROC-AUC | 0.83565098 |
| Average Precision | 0.54008882 |
| Log Loss | 0.35115438 |

The stack's holdout ROC-AUC exceeded XGBoost by about 0.00005758. This small difference is not evidence of statistical superiority, and XGBoost had lower holdout Log Loss.

## Public leaderboard result

The first manual Kaggle submission, Baseline v1, was recorded on 2026-12-06 with Public ROC-AUC **0.83673**. Public leaderboard and local holdout scores use different evaluation data. Their difference (+0.00102144) is descriptive and is not an independent validation estimate. The public notebook itself only generates a submission and does not calculate this Kaggle score.

## Recorded environment and reproduction

The optimization metadata recorded NumPy 2.1.3; pandas 2.3.3; scikit-learn 1.6.1; LightGBM 4.6.0; CatBoost 1.2.10; and XGBoost 3.4.1. The reported run used a Kaggle T4x2 GPU environment; a Python version was not recorded in the saved Kaggle metadata.

Run the public notebook from top to bottom in Kaggle with the S6E12 competition input attached and the GPU accelerator enabled. It writes a validated `/kaggle/working/submission.csv`. No Kaggle upload or submission is initiated by the notebook.

## Limitations

The search was bounded and used one fixed development/holdout split. A single holdout and a single public submission do not quantify score uncertainty. No claim is made that the selected stack is globally optimal or statistically better than the strongest individual model.
