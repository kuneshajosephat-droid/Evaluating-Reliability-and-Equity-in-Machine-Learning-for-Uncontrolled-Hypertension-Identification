# Predictor ablation analysis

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
    confusion_matrix,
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


# Development and test data
development = pd.read_csv(RESULTS / "cohort_2017_2020.csv")
test = pd.read_csv(RESULTS / "cohort_2021_2023.csv")

train, validation = train_test_split(
    development,
    test_size=0.25,
    random_state=SEED,
    stratify=development["uncontrolled"],
)

assert set(train["SEQN"]).isdisjoint(set(validation["SEQN"]))
assert set(train["SEQN"]).isdisjoint(set(test["SEQN"]))
assert set(validation["SEQN"]).isdisjoint(set(test["SEQN"]))

y_train = train["uncontrolled"]
y_validation = validation["uncontrolled"].to_numpy()
y_test = test["uncontrolled"].to_numpy()


# Predictor sets
predictor_sets = {
    "Primary": {
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
    },
    "Primary + waist": {
        "numeric": NUMERIC + ["waist_cm"],
        "categorical": CATEGORICAL,
    },
    "Without race/ethnicity": {
        "numeric": NUMERIC,
        "categorical": [
            column for column in CATEGORICAL
            if column != "race_ethnicity"
        ],
    },
}


def make_preprocessors(numeric, categorical):
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(
            strategy="constant",
            fill_value="Missing",
        )),
        ("encode", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    linear = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", cat_pipe, categorical),
    ])

    tree = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", cat_pipe, categorical),
    ])
    tree.set_output(transform="pandas")

    tabular = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", cat_pipe, categorical),
    ])

    return linear, tree, tabular


def operating_threshold(y, probability):
    fpr, tpr, thresholds = roc_curve(y, probability)
    valid = np.isfinite(thresholds)

    index = np.flatnonzero(valid)[
        np.argmax((tpr - fpr)[valid])
    ]

    return thresholds[index]


def evaluate(y, probability, threshold):
    prediction = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "AUROC": roc_auc_score(y, probability),
        "AUPRC": average_precision_score(y, probability),
        "Brier": brier_score_loss(y, probability),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
    }


def fit_pipeline(model, preprocessor, X_train, X_validation, X_test):
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)

    validation_prob = pipeline.predict_proba(X_validation)[:, 1]
    test_prob = pipeline.predict_proba(X_test)[:, 1]

    return validation_prob, test_prob


results = []
prediction_rows = []


def save_model_result(variant, model, validation_prob, test_prob):
    threshold = operating_threshold(y_validation, validation_prob)

    results.append({
        "Variant": variant,
        "Model": model,
        "Threshold": threshold,
        **evaluate(y_test, test_prob, threshold),
    })

    prediction_rows.extend({
        "SEQN": participant,
        "Variant": variant,
        "Model": model,
        "Probability": probability,
        "Threshold": threshold,
    } for participant, probability in zip(test["SEQN"], test_prob))


for variant, columns in predictor_sets.items():
    numeric = columns["numeric"]
    categorical = columns["categorical"]
    features = numeric + categorical

    X_train = train[features]
    X_validation = validation[features]
    X_test = test[features]

    linear, tree, tabular = make_preprocessors(
        numeric,
        categorical,
    )

    models = [
        (
            "Logistic Regression",
            LogisticRegression(
                C=0.01,
                max_iter=1000,
                random_state=SEED,
            ),
            linear,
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
            tree,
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
            tree,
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
            tree,
        ),
    ]

    for name, model, preprocessor in models:
        validation_prob, test_prob = fit_pipeline(
            model,
            preprocessor,
            X_train,
            X_validation,
            X_test,
        )

        save_model_result(
            variant,
            name,
            validation_prob,
            test_prob,
        )

    # Numeric matrices for TabNet and TabPFN
    X_train_tab = tabular.fit_transform(X_train).astype(np.float32)
    X_validation_tab = tabular.transform(X_validation).astype(np.float32)
    X_test_tab = tabular.transform(X_test).astype(np.float32)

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

    validation_prob = tabnet.predict_proba(X_validation_tab)[:, 1]
    test_prob = tabnet.predict_proba(X_test_tab)[:, 1]

    save_model_result(
        variant,
        "TabNet",
        validation_prob,
        test_prob,
    )

    # TabPFN
    tabpfn = TabPFNClassifier(
        random_state=SEED,
        show_progress_bar=False,
    )

    tabpfn.fit(
        X_train_tab,
        y_train.to_numpy(),
    )

    validation_prob = tabpfn.predict_proba(X_validation_tab)[:, 1]
    test_prob = tabpfn.predict_proba(X_test_tab)[:, 1]

    save_model_result(
        variant,
        "TabPFN",
        validation_prob,
        test_prob,
    )


# Compare each variant with the primary predictors
ablation_results = pd.DataFrame(results)

reference = (
    ablation_results[
        ablation_results["Variant"] == "Primary"
    ]
    .set_index("Model")
)

for metric in ["AUROC", "AUPRC", "Brier"]:
    ablation_results[f"Delta_{metric}"] = ablation_results.apply(
        lambda row: (
            row[metric] - reference.loc[row["Model"], metric]
        ),
        axis=1,
    )


# Save verification outputs without replacing original results
ablation_results.to_csv(
    RESULTS / "ablation_results_check.csv",
    index=False,
)

pd.DataFrame(prediction_rows).to_csv(
    RESULTS / "ablation_predictions.csv",
    index=False,
)


# Compare rerun with original results
original_file = RESULTS / "ablation_results.csv"

if original_file.exists():
    original = pd.read_csv(original_file)

    keys = ["Variant", "Model"]
    metrics = [
        "Threshold",
        "AUROC",
        "AUPRC",
        "Brier",
        "Sensitivity",
        "Specificity",
        "Delta_AUROC",
        "Delta_AUPRC",
        "Delta_Brier",
    ]

    comparison = original.merge(
        ablation_results,
        on=keys,
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )

    if len(comparison) != len(original) or len(comparison) != len(ablation_results):
        raise ValueError("Original and rerun rows do not match.")

    print("\nComparison with original results")
    print("=" * 60)

    for metric in metrics:
        old = comparison[f"{metric}_old"].to_numpy(dtype=float)
        new = comparison[f"{metric}_new"].to_numpy(dtype=float)

        if not np.array_equal(np.isnan(old), np.isnan(new)):
            raise ValueError(f"Missing-value mismatch: {metric}")

        difference = np.abs(old - new)
        maximum = np.nanmax(difference)

        print(f"{metric:18s} Maximum difference: {maximum:.10f}")

else:
    print("\nOriginal ablation_results.csv not found.")


# Output
print("\nAblation Analysis")
print("=" * 100)

display = ablation_results.copy()

columns = [
    "Threshold",
    "AUROC",
    "AUPRC",
    "Brier",
    "Sensitivity",
    "Specificity",
    "Delta_AUROC",
    "Delta_AUPRC",
    "Delta_Brier",
]

display[columns] = display[columns].round(3)

print(display.to_string(index=False))

print("\nSaved:")
print("results/ablation_results_check.csv")
print("results/ablation_predictions.csv")
print("\nOriginal ablation_results.csv was not modified.")