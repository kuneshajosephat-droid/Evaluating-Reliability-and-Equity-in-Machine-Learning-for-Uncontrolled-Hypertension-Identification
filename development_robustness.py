
# Development robustness across model seeds

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier


# Reproducibility
SPLIT_SEED = 6670
MASTER_SEED = 6670

rng = np.random.default_rng(MASTER_SEED)
MODEL_SEEDS = [MASTER_SEED, *rng.integers(1, 1_000_000, size=4).tolist()]

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


# Predictors
NUMERIC = ["age", "bmi", "income_ratio"]

CATEGORICAL = [
    "sex",
    "race_ethnicity",
    "diabetes",
    "smoking",
    "insurance",
    "medication",
    "usual_care",
]

FEATURES = NUMERIC + CATEGORICAL


# Fixed development split
data = pd.read_csv(RESULTS / "cohort_2017_2020.csv")

train, validation = train_test_split(
    data,
    test_size=0.25,
    random_state=SPLIT_SEED,
    stratify=data["uncontrolled"],
)

assert set(train["SEQN"]).isdisjoint(set(validation["SEQN"]))

X_train = train[FEATURES]
X_validation = validation[FEATURES]

y_train = train["uncontrolled"]
y_validation = validation["uncontrolled"]


# Preprocessing
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

linear_preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]),
        NUMERIC,
    ),
    ("categorical", categorical, CATEGORICAL),
])

tree_preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), NUMERIC),
    ("categorical", categorical, CATEGORICAL),
])

tree_preprocessor.set_output(transform="pandas")

tabular_preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), NUMERIC),
    ("categorical", categorical, CATEGORICAL),
])

X_train_tab = tabular_preprocessor.fit_transform(X_train).astype(np.float32)
X_validation_tab = tabular_preprocessor.transform(X_validation).astype(np.float32)


# Evaluation
def evaluate(name, seed, probability):
    return {
        "Model": name,
        "Seed": seed,
        "AUROC": roc_auc_score(y_validation, probability),
        "AUPRC": average_precision_score(y_validation, probability),
        "Brier": brier_score_loss(y_validation, probability),
    }


def fit_model(name, estimator, preprocessor, seed):
    model = Pipeline([
        ("preprocess", preprocessor),
        ("model", estimator),
    ])

    model.fit(X_train, y_train)
    probability = model.predict_proba(X_validation)[:, 1]

    return evaluate(name, seed, probability)


results = []


# Repeat the selected configurations across model seeds
for seed in MODEL_SEEDS:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                C=0.01,
                max_iter=1000,
                random_state=seed,
            ),
            linear_preprocessor,
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=500,
                max_depth=10,
                min_samples_leaf=10,
                random_state=seed,
                n_jobs=-1,
            ),
            tree_preprocessor,
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.1,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            ),
            tree_preprocessor,
        ),
        (
            "LightGBM",
            LGBMClassifier(
                n_estimators=300,
                num_leaves=15,
                learning_rate=0.03,
                random_state=seed,
                verbosity=-1,
                n_jobs=-1,
            ),
            tree_preprocessor,
        ),
    ]

    for name, model, preprocessor in models:
        results.append(
            fit_model(name, model, preprocessor, seed)
        )

    # TabNet
    tabnet = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        seed=seed,
        verbose=0,
    )

    tabnet.fit(
        X_train_tab,
        y_train.to_numpy(),
        eval_set=[(X_validation_tab, y_validation.to_numpy())],
        eval_metric=["auc"],
        max_epochs=100,
        patience=15,
    )

    probability = tabnet.predict_proba(X_validation_tab)[:, 1]
    results.append(evaluate("TabNet", seed, probability))

    # TabPFN
    tabpfn = TabPFNClassifier(
        random_state=seed,
        show_progress_bar=False,
    )

    tabpfn.fit(X_train_tab, y_train.to_numpy())

    probability = tabpfn.predict_proba(X_validation_tab)[:, 1]
    results.append(evaluate("TabPFN", seed, probability))


# Save each run
seed_results = pd.DataFrame(results)

seed_results.to_csv(
    RESULTS / "development_seed_results.csv",
    index=False,
)


# Mean and standard deviation across seeds
summary = (
    seed_results
    .groupby("Model", sort=False)[["AUROC", "AUPRC", "Brier"]]
    .agg(["mean", "std"])
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()
summary.insert(1, "Runs", len(MODEL_SEEDS))

summary.to_csv(
    RESULTS / "development_robustness.csv",
    index=False,
)


# Output
print("\nDevelopment Robustness")
print("=" * 90)

print(
    f"Seeds: {MODEL_SEEDS}\n"
    f"Training: {len(train):,} | "
    f"Validation: {len(validation):,} | "
    f"Participant overlap: 0\n"
)

print(summary.round(3).to_string(index=False))