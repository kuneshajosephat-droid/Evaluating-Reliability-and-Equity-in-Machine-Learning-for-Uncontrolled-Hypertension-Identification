# Model development

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier


SEED = 6670
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

NUMERIC = [
    "age",
    "bmi",
    "income_ratio",
]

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


# Development data
data = pd.read_csv(
    RESULTS / "cohort_2017_2020.csv"
)

train, validation = train_test_split(
    data,
    test_size=0.25,
    random_state=SEED,
    stratify=data["uncontrolled"],
)

train_ids = set(train["SEQN"])
validation_ids = set(validation["SEQN"])

assert train_ids.isdisjoint(validation_ids)

X_train = train[FEATURES]
X_validation = validation[FEATURES]

y_train = train["uncontrolled"]
y_validation = validation["uncontrolled"]


# Preprocessing
categorical = Pipeline([
    (
        "impute",
        SimpleImputer(
            strategy="constant",
            fill_value="Missing",
        ),
    ),
    (
        "encode",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        ),
    ),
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
    (
        "numeric",
        SimpleImputer(strategy="median"),
        NUMERIC,
    ),
    ("categorical", categorical, CATEGORICAL),
])

tree_preprocessor.set_output(transform="pandas")


# Evaluation helpers
def evaluate(prob):
    return {
        "AUROC": roc_auc_score(y_validation, prob),
        "AUPRC": average_precision_score(
            y_validation,
            prob,
        ),
        "Brier": brier_score_loss(
            y_validation,
            prob,
        ),
    }


def operating_point(prob):
    fpr, tpr, thresholds = roc_curve(
        y_validation,
        prob,
    )

    valid = np.isfinite(thresholds)
    valid_indices = np.flatnonzero(valid)

    index = valid_indices[
        np.argmax((tpr - fpr)[valid])
    ]

    return {
        "Threshold": thresholds[index],
        "Sensitivity": tpr[index],
        "Specificity": 1 - fpr[index],
    }


def select_best(rows, probabilities):
    frame = pd.DataFrame(rows)
    index = frame["AUROC"].idxmax()

    selected = frame.loc[index].to_dict()
    selected.update(
        operating_point(probabilities[index])
    )

    return selected


validation_results = []
tuning_results = []


# Logistic regression
rows = []
probabilities = []

for c in [0.01, 0.1, 1, 10, 100]:

    model = Pipeline([
        ("preprocess", linear_preprocessor),
        (
            "model",
            LogisticRegression(
                C=c,
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    prob = model.predict_proba(X_validation)[:, 1]

    rows.append({
        "Model": "Logistic Regression",
        "Parameters": f"C={c}",
        **evaluate(prob),
    })

    probabilities.append(prob)

tuning_results.extend(rows)
validation_results.append(
    select_best(rows, probabilities)
)


# Random forest
rows = []
probabilities = []

for trees, depth, leaf in product(
    [200, 500],
    [None, 5, 10],
    [1, 5, 10],
):

    model = Pipeline([
        ("preprocess", tree_preprocessor),
        (
            "model",
            RandomForestClassifier(
                n_estimators=trees,
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    prob = model.predict_proba(X_validation)[:, 1]

    rows.append({
        "Model": "Random Forest",
        "Parameters": (
            f"trees={trees}, depth={depth}, "
            f"leaf={leaf}"
        ),
        **evaluate(prob),
    })

    probabilities.append(prob)

tuning_results.extend(rows)
validation_results.append(
    select_best(rows, probabilities)
)


# XGBoost
rows = []
probabilities = []

for trees, depth, rate in product(
    [100, 300],
    [3, 5],
    [0.03, 0.1],
):

    model = Pipeline([
        ("preprocess", tree_preprocessor),
        (
            "model",
            XGBClassifier(
                n_estimators=trees,
                max_depth=depth,
                learning_rate=rate,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    prob = model.predict_proba(X_validation)[:, 1]

    rows.append({
        "Model": "XGBoost",
        "Parameters": (
            f"trees={trees}, depth={depth}, "
            f"rate={rate}"
        ),
        **evaluate(prob),
    })

    probabilities.append(prob)

tuning_results.extend(rows)
validation_results.append(
    select_best(rows, probabilities)
)


# LightGBM
rows = []
probabilities = []

for trees, leaves, rate in product(
    [100, 300],
    [15, 31],
    [0.03, 0.1],
):

    model = Pipeline([
        ("preprocess", tree_preprocessor),
        (
            "model",
            LGBMClassifier(
                n_estimators=trees,
                num_leaves=leaves,
                learning_rate=rate,
                random_state=SEED,
                verbosity=-1,
                n_jobs=-1,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    prob = model.predict_proba(X_validation)[:, 1]

    rows.append({
        "Model": "LightGBM",
        "Parameters": (
            f"trees={trees}, leaves={leaves}, "
            f"rate={rate}"
        ),
        **evaluate(prob),
    })

    probabilities.append(prob)

tuning_results.extend(rows)
validation_results.append(
    select_best(rows, probabilities)
)


# Numeric matrices for TabNet and TabPFN
tabular_preprocessor = ColumnTransformer([
    (
        "numeric",
        SimpleImputer(strategy="median"),
        NUMERIC,
    ),
    ("categorical", categorical, CATEGORICAL),
])

X_train_tab = tabular_preprocessor.fit_transform(
    X_train
).astype(np.float32)

X_validation_tab = tabular_preprocessor.transform(
    X_validation
).astype(np.float32)


# TabNet
rows = []
probabilities = []

for width, steps in product(
    [8, 16],
    [3, 5],
):

    model = TabNetClassifier(
        n_d=width,
        n_a=width,
        n_steps=steps,
        seed=SEED,
        verbose=0,
    )

    model.fit(
        X_train_tab,
        y_train.to_numpy(),
        eval_set=[
            (
                X_validation_tab,
                y_validation.to_numpy(),
            )
        ],
        eval_metric=["auc"],
        max_epochs=100,
        patience=15,
    )

    prob = model.predict_proba(
        X_validation_tab
    )[:, 1]

    rows.append({
        "Model": "TabNet",
        "Parameters": (
            f"width={width}, steps={steps}"
        ),
        **evaluate(prob),
    })

    probabilities.append(prob)

tuning_results.extend(rows)
validation_results.append(
    select_best(rows, probabilities)
)


# TabPFN
tabpfn = TabPFNClassifier()

tabpfn.fit(
    X_train_tab,
    y_train.to_numpy(),
)

prob = tabpfn.predict_proba(
    X_validation_tab
)[:, 1]

tabpfn_result = {
    "Model": "TabPFN",
    "Parameters": "pretrained default",
    **evaluate(prob),
    **operating_point(prob),
}

validation_results.append(tabpfn_result)
tuning_results.append({
    "Model": "TabPFN",
    "Parameters": "pretrained default",
    **evaluate(prob),
})


# results
validation_results = pd.DataFrame(
    validation_results
)

tuning_results = pd.DataFrame(
    tuning_results
)

validation_results.to_csv(
    RESULTS / "validation_results.csv",
    index=False,
)

tuning_results.to_csv(
    RESULTS / "tuning_results.csv",
    index=False,
)


# Output
print("\nDevelopment Sample")
print("=" * 90)

print(
    f"Training: {len(train):,} | "
    f"Validation: {len(validation):,} | "
    f"Participant overlap: "
    f"{len(train_ids & validation_ids)}"
)

print("\nValidation Results")
print("=" * 90)

display = validation_results.copy()

for column in [
    "AUROC",
    "AUPRC",
    "Brier",
    "Threshold",
    "Sensitivity",
    "Specificity",
]:
    display[column] = display[column].round(3)

print(display.to_string(index=False))