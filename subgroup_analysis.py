# Subgroup performance on the later-cycle test cohort

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)


SEED = 6670
N_BOOTSTRAPS = 2000

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

MODEL_COLUMNS = {
    "Logistic Regression": "logistic_regression_prob",
    "Random Forest": "random_forest_prob",
    "XGBoost": "xgboost_prob",
    "LightGBM": "lightgbm_prob",
    "TabNet": "tabnet_prob",
    "TabPFN": "tabpfn_prob",
}


# Final test predictions and fixed validation thresholds
data = pd.read_csv(RESULTS / "test_predictions.csv")
validation = pd.read_csv(RESULTS / "validation_results.csv")

thresholds = dict(
    zip(validation["Model"], validation["Threshold"])
)

data["age_group"] = pd.cut(
    data["age"],
    bins=[17, 44, 64, np.inf],
    labels=["18-44", "45-64", "65+"],
)

subgroups = [
    "age_group",
    "sex",
    "race_ethnicity",
    "insurance",
    "medication",
]


def metrics(y, probability, threshold):
    prediction = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "AUROC": roc_auc_score(y, probability),
        "AUPRC": average_precision_score(y, probability),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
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
            metrics(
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


def evaluate_group(group, probability, threshold):
    y = group["uncontrolled"].to_numpy()
    estimates = metrics(y, probability, threshold)
    intervals = bootstrap_ci(y, probability, threshold)

    result = {
        "N": len(group),
        "Uncontrolled": int(y.sum()),
        "Prevalence": y.mean(),
    }

    for metric, estimate in estimates.items():
        low, high = intervals[metric]

        result[metric] = estimate
        result[f"{metric}_low"] = low
        result[f"{metric}_high"] = high

    return result


results = []

for subgroup in subgroups:
    for level, group in data.groupby(subgroup, observed=True):
        for model, column in MODEL_COLUMNS.items():
            results.append({
                "Subgroup": subgroup,
                "Level": level,
                "Model": model,
                **evaluate_group(
                    group,
                    group[column].to_numpy(),
                    thresholds[model],
                ),
            })


subgroup_results = pd.DataFrame(results)

subgroup_results.to_csv(
    RESULTS / "subgroup_results.csv",
    index=False,
)


print("\nSubgroup Analysis with 95% Confidence Intervals")
print("=" * 120)

display = subgroup_results.copy()

metric_columns = [
    column
    for column in display.columns
    if column not in [
        "Subgroup",
        "Level",
        "Model",
        "N",
        "Uncontrolled",
    ]
]

display[metric_columns] = display[metric_columns].round(3)

print(display.to_string(index=False))