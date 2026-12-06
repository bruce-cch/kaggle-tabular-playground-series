# Tabular Playground Series Portfolio

A collection of practical machine-learning projects for Kaggle's Tabular Playground Series. Each competition folder presents its data, modeling approach, validation evidence, and recorded leaderboard results in a reproducible, reviewable format.

## Competition portfolio

| Competition | Problem | Leaderboard result as documented | Local validation result |
|---|---|---|---|
| S6E09 | Predicting Electric Vehicle Purchase | 0.94113 (metric and board type not recorded) | Not recorded |
| S6E10 | Predicting Airline Satisfaction | 0.95862 (metric and board type not recorded) | Not recorded |
| S6E11 | Predicting Credit Card Fraud | 0.94700, V3 (leaderboard metric and board type not specified in the project README) | Meta CV ROC-AUC 0.946691; the S6E11 project documents a fold-overlap leakage caveat |
| S6E12 | Predicting Employee Attrition | Public ROC-AUC 0.83673, Baseline v1 | Selection CV ROC-AUC 0.83526893; independent holdout ROC-AUC 0.83570856 |

The S6E09 and S6E10 values preserve the portfolio's previous score entries; their metric and leaderboard type were not documented. Leaderboard scores and local validation results are separate evaluations and should not be compared as if they shared the same rows or protocol. S6E12's public notebook is prepared in this repository but has not yet been published on Kaggle.

## Repository structure

```text
Tabular Playground Series/
??? README.md
??? S6E11 Predicting Credit Card Fraud/
?   ??? README.md
?   ??? KAGGLE_NOTEBOOK_DESCRIPTION.md
?   ??? PUBLICATION_CHECKLIST.md
?   ??? playground-s6e11-stacking-public.ipynb
?   ??? playground-s6e11-stacking.ipynb
?   ??? src/playground_s6e11_stacking.py
?   ??? docs/EXPERIMENT_ANALYSIS.md
??? S6E12 Predicting Employee Attrition/
    ??? README.md
    ??? KAGGLE_NOTEBOOK_DESCRIPTION.md
    ??? notebooks/s6e12_predicting_employee_attrition_public.ipynb
    ??? docs/METHODOLOGY_AND_RESULTS.md
```

The earlier S6E09 and S6E10 score entries are retained above, but those project files are not present in this checkout. S6E12's public notebook is self-contained and includes its model implementation inline; no dataset, model binary, or private source package is included.

## Engineering and reproducibility

- Keep competition data out of the repository; use Kaggle's mounted input paths.
- Record model configuration, target/ID handling, random seeds, validation design, and package/hardware constraints.
- Fit learned preprocessing within each training fold and align OOF features by row.
- Report public leaderboard scores separately from cross-validation and holdout results.
- Preserve prior experiment results and label each new submission by version and date.
- Validate submission schema, IDs, missing values, and probability ranges before manual upload.
- State limitations and avoid claims of model superiority unsupported by independent evaluation.
