
# later-cycle test evaluation

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier


SEED = 6670
N_BOOTSTRAPS = 2000

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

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


# Development and test data
development = pd.read_csv(RESULTS / "cohort_2017_2020.csv")
test = pd.read_csv(RESULTS / "cohort_2021_2023.csv")

train, _ = train_test_split(
    development,
    test_size=0.25,
    random_state=SEED,
    stratify=development["uncontrolled"],
)

assert set(train["SEQN"]).isdisjoint(set(test["SEQN"]))

X_train, X_test = train[FEATURES], test[FEATURES]
y_train = train["uncontrolled"]
y_test = test["uncontrolled"].to_numpy()


# Validation-selected thresholds
validation = pd.read_csv(RESULTS / "validation_results.csv")

thresholds = dict(
    zip(validation["Model"], validation["Threshold"])
)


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
X_test_tab = tabular_preprocessor.transform(X_test).astype(np.float32)


# Evaluation
def calibration_stats(y, probability):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    predicted_logit = logit(probability)

    model = sm.Logit(
        y,
        sm.add_constant(predicted_logit),
    ).fit(disp=False)

    return model.params[0], model.params[1]


def calculate_metrics(y, probability, threshold):
    prediction = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    ).ravel()

    intercept, slope = calibration_stats(y, probability)

    return {
        "AUROC": roc_auc_score(y, probability),
        "AUPRC": average_precision_score(y, probability),
        "Brier": brier_score_loss(y, probability),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Calibration_intercept": intercept,
        "Calibration_slope": slope,
    }


def bootstrap_ci(y, probability, threshold):
    rng = np.random.default_rng(SEED)
    rows = []

    while len(rows) < N_BOOTSTRAPS:
        index = rng.integers(0, len(y), size=len(y))
        y_sample = y[index]

        if np.unique(y_sample).size < 2:
            continue

        rows.append(
            calculate_metrics(
                y_sample,
                probability[index],
                threshold,
            )
        )

    bootstrap = pd.DataFrame(rows)

    return {
        metric: (
            bootstrap[metric].quantile(0.025),
            bootstrap[metric].quantile(0.975),
        )
        for metric in bootstrap.columns
    }


def evaluate_model(name, probability):
    threshold = thresholds[name]
    estimates = calculate_metrics(y_test, probability, threshold)
    intervals = bootstrap_ci(y_test, probability, threshold)

    result = {
        "Model": name,
        "Threshold": threshold,
    }

    for metric, estimate in estimates.items():
        result[metric] = estimate
        result[f"{metric}_low"] = intervals[metric][0]
        result[f"{metric}_high"] = intervals[metric][1]

    return result


def fit_pipeline(model, preprocessor):
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)
    return pipeline.predict_proba(X_test)[:, 1]


probabilities = {}


# Selected conventional models
models = [
    (
        "Logistic Regression",
        LogisticRegression(
            C=0.01,
            max_iter=1000,
            random_state=SEED,
        ),
        linear_preprocessor,
    ),
    (
        "Random Forest",
        RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=10,
            random_state=SEED,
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
            random_state=SEED,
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
            random_state=SEED,
            verbosity=-1,
            n_jobs=-1,
        ),
        tree_preprocessor,
    ),
]

for name, model, preprocessor in models:
    probabilities[name] = fit_pipeline(model, preprocessor)


# TabNet
tabnet = TabNetClassifier(
    n_d=16,
    n_a=16,
    n_steps=3,
    seed=SEED,
    verbose=0,
)

tabnet.fit(
    X_train_tab,
    y_train.to_numpy(),
    max_epochs=77,
)

probabilities["TabNet"] = tabnet.predict_proba(X_test_tab)[:, 1]


# TabPFN
tabpfn = TabPFNClassifier(
    random_state=SEED,
    show_progress_bar=False,
)

tabpfn.fit(X_train_tab, y_train.to_numpy())
probabilities["TabPFN"] = tabpfn.predict_proba(X_test_tab)[:, 1]


# Final test results
test_results = pd.DataFrame([
    evaluate_model(name, probability)
    for name, probability in probabilities.items()
])

test_results.to_csv(
    RESULTS / "test_results.csv",
    index=False,
)


# Participant-level predictions for later analyses
prediction_columns = [
    "SEQN",
    "uncontrolled",
    "age",
    "sex",
    "race_ethnicity",
    "insurance",
    "medication",
]

predictions = test[prediction_columns].copy()

for name, probability in probabilities.items():
    label = name.lower().replace(" ", "_")

    predictions[f"{label}_prob"] = probability
    predictions[f"{label}_pred"] = (
        probability >= thresholds[name]
    ).astype(int)

predictions.to_csv(
    RESULTS / "test_predictions.csv",
    index=False,
)


# Output
print("\nFinal Test Evaluation")
print("=" * 100)

print(
    f"Training: {len(train):,} | "
    f"Test: {len(test):,} | "
    f"Participant overlap: "
    f"{len(set(train['SEQN']) & set(test['SEQN']))}"
)

display_columns = [
    "Model",
    "Threshold",
    "AUROC",
    "AUROC_low",
    "AUROC_high",
    "AUPRC",
    "AUPRC_low",
    "AUPRC_high",
    "Brier",
    "Brier_low",
    "Brier_high",
    "Sensitivity",
    "Sensitivity_low",
    "Sensitivity_high",
    "Specificity",
    "Specificity_low",
    "Specificity_high",
    "Calibration_intercept",
    "Calibration_intercept_low",
    "Calibration_intercept_high",
    "Calibration_slope",
    "Calibration_slope_low",
    "Calibration_slope_high",
]

print(
    "\n"
    + test_results[
        display_columns
    ].round(3).to_string(index=False)
)