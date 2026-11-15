# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')



# ============================================================
# Kaggle Playground S6E11
# Two-Level Stacking Ensemble
#
# Level 1:
#   LightGBM
#   XGBoost
#   CatBoost
#   Logistic Regression
#
# Level 2:
#   Logistic (weak regularization)
#   Logistic L1
#   Logistic L2
#   Ridge Regression
#
# Full train.csv + 5-Fold OOF
# Output: submission.csv
# ============================================================

import os
import gc
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier



# ============================================================
# 0. CONFIGURATION & AUTOMATIC DATA PATH DETECTION
# ============================================================

import os
import glob
import time
import gc
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from pathlib import Path

RANDOM_STATE = 42
N_SPLITS = 5
TARGET = "is_fraud"
ID_COL = "id"

OUTPUT_PATH = "/kaggle/working/submission.csv"

np.random.seed(RANDOM_STATE)

print("=" * 65)
print("SEARCHING KAGGLE DATASET")
print("=" * 65)

# Automatically search for train.csv
train_files = glob.glob(
    "/kaggle/input/**/train.csv",
    recursive=True
)

# Find directories containing all required files
valid_dirs = []

for file in train_files:

    folder = Path(file).parent

    required_files = [
        folder / "train.csv",
        folder / "test.csv",
        folder / "sample_submission.csv"
    ]

    if all(f.exists() for f in required_files):
        valid_dirs.append(folder)

# Prefer the target competition directory
preferred_dirs = [
    folder for folder in valid_dirs
    if "playground-series-s6e11" in str(folder).lower()
]

if len(preferred_dirs) == 1:

    DATA_PATH = str(preferred_dirs[0]) + "/"

elif len(valid_dirs) == 1:

    DATA_PATH = str(valid_dirs[0]) + "/"

else:

    print("\nAvailable dataset directories:")

    for folder in valid_dirs:
        print(folder)

    raise FileNotFoundError(
        "Cannot uniquely identify the competition dataset. "
        "Please check the directories above."
    )

print("\nDataset Path:", DATA_PATH)


# ============================================================
# 1. LOAD DATA
# ============================================================

start_time = time.time()

train = pd.read_csv(
    DATA_PATH + "train.csv"
)

test = pd.read_csv(
    DATA_PATH + "test.csv"
)

sample_submission = pd.read_csv(
    DATA_PATH + "sample_submission.csv"
)

print("\nTrain Shape:", train.shape)
print("Test Shape:", test.shape)

print(
    "Sample Submission Shape:",
    sample_submission.shape
)

print("\nTarget Distribution:")
print(train[TARGET].value_counts(normalize=True))

print("\nDataset loaded successfully!")


# ============================================================
# 1.1 DEFINE FEATURES AND TARGET
# ============================================================

y = train[TARGET].astype(int)

X = train.drop(
    columns=[TARGET, ID_COL]
).copy()

X_test = test.drop(
    columns=[ID_COL]
).copy()

test_ids = test[ID_COL].copy()

# Verify feature alignment
assert X.columns.tolist() == X_test.columns.tolist()

print("\nFeature Engineering Setup:")
print("X Shape:", X.shape)
print("X_test Shape:", X_test.shape)
print("y Shape:", y.shape)

print("\nFeature Columns:")
print(X.columns.tolist())

print("\nFeature setup completed!")




# ============================================================
# 2. FEATURE TYPES
# ============================================================

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

boolean_features = X.select_dtypes(
    include=["bool"]
).columns.tolist()

numerical_features = [
    c for c in X.columns
    if c not in categorical_features + boolean_features
]

# Convert boolean features to integer
for col in boolean_features:
    X[col] = X[col].astype("int8")
    X_test[col] = X_test[col].astype("int8")

# Align categorical levels across train and test
for col in categorical_features:

    X[col] = X[col].astype(str)
    X_test[col] = X_test[col].astype(str)

    categories = pd.Index(
        pd.concat(
            [X[col], X_test[col]],
            ignore_index=True
        ).unique()
    )

    X[col] = pd.Categorical(
        X[col], categories=categories
    )

    X_test[col] = pd.Categorical(
        X_test[col], categories=categories
    )

# LightGBM and CatBoost use native categorical data
X_lgb = X.copy()
X_test_lgb = X_test.copy()

X_cat = X.copy()
X_test_cat = X_test.copy()

for col in categorical_features:
    X_cat[col] = X_cat[col].astype(str)
    X_test_cat[col] = X_test_cat[col].astype(str)

# XGBoost and Logistic use One-Hot Encoding
# All preprocessing is fitted inside each fold.

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Boolean features:", len(boolean_features))


# ============================================================
# 3. PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features + boolean_features),
    ("cat", categorical_pipeline, categorical_features)
])


def make_xgb_preprocessor():

    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"),
         numerical_features + boolean_features),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            ))
        ]), categorical_features)
    ])


# ============================================================
# 4. BASE MODEL FACTORIES
# ============================================================

def make_lightgbm():

    return LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.04,
        max_depth=-1,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="binary",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1
    )


def make_xgboost():

    return XGBClassifier(
        n_estimators=900,
        max_depth=6,
        learning_rate=0.04,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def make_catboost():

    return CatBoostClassifier(
        iterations=900,
        depth=6,
        learning_rate=0.04,
        loss_function="Logloss",
        eval_metric="AUC",
        l2_leaf_reg=5,
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1
    )


def make_logistic():

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=300,
            random_state=RANDOM_STATE
        ))
    ])


# ============================================================
# 5. MODEL REGISTRY
# ============================================================

BASE_MODELS = {
    "LightGBM": make_lightgbm,
    "XGBoost": make_xgboost,
    "CatBoost": make_catboost,
    "Logistic": make_logistic
}

BASE_NAMES = list(BASE_MODELS.keys())

# OOF predictions
oof_predictions = np.zeros(
    (len(X), len(BASE_NAMES)),
    dtype=np.float32
)

# Test predictions
test_predictions = np.zeros(
    (len(X_test), len(BASE_NAMES)),
    dtype=np.float32
)

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# 6. FIVE-FOLD OOF TRAINING
# ============================================================

print("\n" + "=" * 65)
print("LEVEL 1: BASE MODEL TRAINING")
print("=" * 65)

for model_idx, (model_name, model_factory) in enumerate(
    BASE_MODELS.items()
):

    print(f"\n{'=' * 55}")
    print(f"Training Base Model: {model_name}")
    print(f"{'=' * 55}")

    model_start = time.time()

    fold_test_predictions = []

    for fold, (train_idx, valid_idx) in enumerate(
        skf.split(X, y)
    ):

        print(f"\nFold {fold + 1}/{N_SPLITS}")

        X_train_fold = X.iloc[train_idx]
        X_valid_fold = X.iloc[valid_idx]

        y_train_fold = y.iloc[train_idx]
        y_valid_fold = y.iloc[valid_idx]

        # ----------------------------------------------------
        # LightGBM
        # ----------------------------------------------------

        if model_name == "LightGBM":

            model = model_factory()

            model.fit(
                X_lgb.iloc[train_idx],
                y_train_fold,
                categorical_feature=categorical_features
            )

            valid_pred = model.predict_proba(
                X_lgb.iloc[valid_idx]
            )[:, 1]

            test_pred = model.predict_proba(
                X_test_lgb
            )[:, 1]

        # ----------------------------------------------------
        # XGBoost
        # ----------------------------------------------------

        elif model_name == "XGBoost":

            model_preprocessor = make_xgb_preprocessor()

            X_tr = model_preprocessor.fit_transform(
                X_train_fold
            )

            X_val = model_preprocessor.transform(
                X_valid_fold
            )

            X_te = model_preprocessor.transform(
                X_test
            )

            model = model_factory()

            model.fit(X_tr, y_train_fold)

            valid_pred = model.predict_proba(X_val)[:, 1]

            test_pred = model.predict_proba(X_te)[:, 1]

            del X_tr, X_val, X_te, model_preprocessor

        # ----------------------------------------------------
        # CatBoost
        # ----------------------------------------------------

        elif model_name == "CatBoost":

            model = model_factory()

            model.fit(
                X_cat.iloc[train_idx],
                y_train_fold,
                cat_features=categorical_features
            )

            valid_pred = model.predict_proba(
                X_cat.iloc[valid_idx]
            )[:, 1]

            test_pred = model.predict_proba(
                X_test_cat
            )[:, 1]

        # ----------------------------------------------------
        # Logistic Regression
        # ----------------------------------------------------

        elif model_name == "Logistic":

            model = model_factory()

            model.fit(
                X.iloc[train_idx],
                y_train_fold
            )

            valid_pred = model.predict_proba(
                X.iloc[valid_idx]
            )[:, 1]

            test_pred = model.predict_proba(
                X_test
            )[:, 1]

        # ----------------------------------------------------
        # Save OOF and Test Predictions
        # ----------------------------------------------------

        oof_predictions[valid_idx, model_idx] = valid_pred

        fold_test_predictions.append(test_pred)

        fold_auc = roc_auc_score(
            y_valid_fold,
            valid_pred
        )

        print(f"Fold AUC: {fold_auc:.6f}")

        del model
        gc.collect()

    # Average test predictions across 5 folds
    test_predictions[:, model_idx] = np.mean(
        fold_test_predictions,
        axis=0
    )

    model_oof_auc = roc_auc_score(
        y,
        oof_predictions[:, model_idx]
    )

    print("\nOOF AUC:", round(model_oof_auc, 6))

    print(
        "Model Time:",
        round((time.time() - model_start) / 60, 2),
        "minutes"
    )


# ============================================================
# 7. OOF META FEATURES
# ============================================================

print("\n" + "=" * 65)
print("LEVEL 1: OOF META FEATURES")
print("=" * 65)

meta_train = pd.DataFrame(
    oof_predictions,
    columns=BASE_NAMES
)

meta_test = pd.DataFrame(
    test_predictions,
    columns=BASE_NAMES
)

print("\nMeta Train Shape:", meta_train.shape)
print("Meta Test Shape:", meta_test.shape)

print("\nIndividual Base Model OOF AUC:")

for col in BASE_NAMES:

    auc = roc_auc_score(y, meta_train[col])

    print(f"{col:20s}: {auc:.6f}")


print("\nOOF Meta Features Preview:")
print(meta_train.head())



# ============================================================
# 8. LEVEL 2: META MODEL CANDIDATES
# ============================================================

def make_meta_models():

    return {

        "Logistic": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1e6,
                penalty="l2",
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Logistic_L1": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=0.1,
                penalty="l1",
                solver="liblinear",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Logistic_L2": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,
                penalty="l2",
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ])
    }



# ============================================================
# 9. META MODEL CROSS VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("LEVEL 2: META MODEL SELECTION")
print("=" * 65)

meta_models = make_meta_models()

meta_results = []

meta_skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE + 1
)

for meta_name, meta_model in meta_models.items():

    print(f"\nEvaluating: {meta_name}")

    fold_scores = []

    for fold, (train_idx, valid_idx) in enumerate(
        meta_skf.split(meta_train, y)
    ):

        X_meta_train = meta_train.iloc[train_idx]
        X_meta_valid = meta_train.iloc[valid_idx]

        y_meta_train = y.iloc[train_idx]
        y_meta_valid = y.iloc[valid_idx]

        meta_model.fit(
            X_meta_train,
            y_meta_train
        )

        if meta_name == "Ridge":

            valid_pred = meta_model.predict(
                X_meta_valid
            )

        else:

            valid_pred = meta_model.predict_proba(
                X_meta_valid
            )[:, 1]

        auc = roc_auc_score(
            y_meta_valid,
            valid_pred
        )

        fold_scores.append(auc)

        print(f"Fold {fold + 1}: {auc:.6f}")

    mean_auc = np.mean(fold_scores)
    std_auc = np.std(fold_scores)

    meta_results.append({
        "Model": meta_name,
        "Mean_AUC": mean_auc,
        "Std_AUC": std_auc
    })

    print(
        f"{meta_name}: "
        f"{mean_auc:.6f} +/- {std_auc:.6f}"
    )


# ============================================================
# 10. SELECT BEST META MODEL
# ============================================================

meta_results_df = pd.DataFrame(meta_results)

meta_results_df = meta_results_df.sort_values(
    "Mean_AUC",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 65)
print("META MODEL COMPARISON")
print("=" * 65)

print(meta_results_df.to_string(index=False))

best_meta_name = meta_results_df.loc[0, "Model"]

print("\nSelected Meta Model:", best_meta_name)



# ============================================================
# 11. TRAIN FINAL META MODEL
# ============================================================

print("\n" + "=" * 65)
print("TRAINING FINAL META MODEL")
print("=" * 65)

final_meta_model = make_meta_models()[best_meta_name]

final_meta_model.fit(
    meta_train,
    y
)

final_predictions = final_meta_model.predict_proba(
    meta_test
)[:, 1]




# ============================================================
# 12. GENERATE SUBMISSION
# ============================================================

submission = sample_submission.copy()

submission[ID_COL] = test_ids.values
submission[TARGET] = final_predictions

submission = submission[
    sample_submission.columns
]

assert submission[TARGET].notna().all()
assert submission[TARGET].between(0, 1).all()

submission.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSubmission saved:", OUTPUT_PATH)
print(submission.head())
print(submission[TARGET].describe())



# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FINAL REPORT")
print("=" * 65)

print("\nBase Model OOF AUC:")

for i, name in enumerate(BASE_NAMES):

    auc = roc_auc_score(
        y,
        oof_predictions[:, i]
    )

    print(f"{name:20s}: {auc:.6f}")


print("\nMeta Model Results:")
print(meta_results_df.to_string(index=False))

print("\nSelected Meta Model:", best_meta_name)

print("\nSubmission Shape:", submission.shape)

print("\nSubmission Preview:")
print(submission.head())

print("\nPrediction Statistics:")
print(submission[TARGET].describe())

print("\nPrediction NaN:", submission[TARGET].isna().sum())

print("\nOutput File:", OUTPUT_PATH)

print(
    "\nTotal Runtime:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("\n" + "=" * 65)
print("STACKING ENSEMBLE COMPLETED!")
print("=" * 65)



# ============================================================
# SAVE CURRENT STACKING EXPERIMENT
# ============================================================

import os
import joblib
import json
import numpy as np

SAVE_DIR = "/kaggle/working/stacking_v1"

os.makedirs(SAVE_DIR, exist_ok=True)

# 1. Save final meta model
joblib.dump(
    final_meta_model,
    f"{SAVE_DIR}/final_meta_model.joblib"
)

# 2. Save OOF and test meta features
meta_train.to_csv(
    f"{SAVE_DIR}/meta_train.csv",
    index=False
)

meta_test.to_csv(
    f"{SAVE_DIR}/meta_test.csv",
    index=False
)

# 3. Save raw base model predictions
np.savez_compressed(
    f"{SAVE_DIR}/base_predictions.npz",
    oof_predictions=oof_predictions,
    test_predictions=test_predictions,
    y=y.to_numpy()
)

# 4. Save submission
submission.to_csv(
    f"{SAVE_DIR}/submission.csv",
    index=False
)

# 5. Save experiment metadata
metadata = {
    "experiment": "Two-Level Stacking Ensemble",
    "version": "v1.0",
    "n_splits": N_SPLITS,
    "random_state": RANDOM_STATE,
    "base_models": BASE_NAMES,
    "meta_candidates": [
        "Logistic",
        "Logistic_L1",
        "Logistic_L2"
    ],
    "selected_meta_model": best_meta_name,
    "train_rows": len(train),
    "test_rows": len(test),
    "meta_features": meta_train.shape[1],
    "base_oof_auc": {
        name: float(roc_auc_score(y, meta_train[name]))
        for name in BASE_NAMES
    },
    "meta_cv_results": meta_results_df.to_dict(
        orient="records"
    )
}

with open(
    f"{SAVE_DIR}/metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

print("=" * 60)
print("STACKING EXPERIMENT SAVED")
print("=" * 60)

for file in sorted(os.listdir(SAVE_DIR)):

    path = os.path.join(SAVE_DIR, file)

    print(
        file,
        f"{os.path.getsize(path) / 1024 / 1024:.2f} MB"
    )

print("\nDirectory:", SAVE_DIR)



import os

ARTIFACT_DIR = "/kaggle/working/stacking_v1"

print("Directory exists:", os.path.isdir(ARTIFACT_DIR))

if os.path.isdir(ARTIFACT_DIR):

    for filename in sorted(os.listdir(ARTIFACT_DIR)):

        path = os.path.join(ARTIFACT_DIR, filename)

        if os.path.isfile(path):

            size_mb = os.path.getsize(path) / 1024 / 1024

            print(
                f"{filename:35s} "
                f"{size_mb:8.2f} MB"
            )
