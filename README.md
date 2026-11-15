# Kaggle — Tabular Playground Series Portfolio

A collection of machine learning projects developed for Kaggle's **Tabular Playground Series** competitions.

This repository documents competition workflows, exploratory data analysis, feature engineering, model development, validation strategies, ensemble experiments, and leaderboard results. Each competition is maintained as an independent project so that experiments and findings can be reviewed and reproduced.

## Competition Portfolio

| Competition | Problem | Kaggle Score |
|---|---|---:|
| S6E09 | Predicting Electric Vehicle Purchase | **0.94113** |
| S6E10 | Predicting Airline Satisfaction | **0.95862** |
| S6E10 | Predicting Credit Card Fraud | **0.94700** |

> Scores are the results currently recorded for this portfolio. The evaluation metric and leaderboard type (Public or Private) should be documented in each competition's project README when confirmed.

## Repository Structure

```text
Tabular Playground Series/
│
├── README.md
├── .gitignore
│
├── S6E09 Predicting Electric Vehicle Purchase/
│   ├── README.md
│   ├── notebooks/
│   ├── src/
│   └── docs/
│
├── S6E10 Predicting Airline Satisfaction/
│   ├── README.md
│   ├── notebooks/
│   ├── src/
│   └── docs/
│
└── S6E10 Predicting Credit Card Fraud/
    ├── README.md
    ├── notebooks/
    ├── src/
    └── docs/
```

The directory names above are an initial organizational proposal. They can be aligned with the exact competition identifiers and titles before the repository is made public.

## Project Documentation

Each competition folder should contain the following materials where applicable:

- **README.md** — competition overview, dataset summary, approach, key results, and lessons learned.
- **notebooks/** — Kaggle notebooks and exploratory experiments.
- **src/** — reusable Python scripts and model implementation.
- **docs/** — experiment analysis, model comparisons, architecture notes, and improvement plans.

## Engineering Principles

- Keep each competition's data, code, experiments, and results in its own directory.
- Distinguish local cross-validation results from Kaggle leaderboard scores.
- Record the evaluation metric, validation strategy, and whether a leaderboard score is Public or Private.
- Record model configurations, random seeds, runtime, and hardware when available.
- Preserve meaningful experiment versions instead of silently overwriting previous results.
- Document limitations, potential data leakage, and reproducibility constraints.
- Do not commit competition datasets, credentials, API tokens, or other private information.

## About This Portfolio

The goal of this repository is to build a structured record of practical machine learning work, including tabular data analysis, classification, feature preprocessing, gradient-boosting models, linear models, and ensemble learning.

New Tabular Playground Series projects will be added over time using the same documentation structure.
