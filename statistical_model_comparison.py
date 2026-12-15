
## Statistical comparison , Test cohort 
# Statistical comparison of models on the test cohort

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from statsmodels.stats.multitest import multipletests


SEED = 6670
N_BOOTSTRAPS = 2000
BASELINE = "Logistic Regression"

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


# Final test predictions
data = pd.read_csv(RESULTS / "test_predictions.csv")

y = data["uncontrolled"].to_numpy()
baseline = data[MODEL_COLUMNS[BASELINE]].to_numpy()


def metrics(y, probability):
    return {
        "AUROC": roc_auc_score(y, probability),
        "AUPRC": average_precision_score(y, probability),
        "Brier": brier_score_loss(y, probability),
    }


def compare(name, probability):
    baseline_scores = metrics(y, baseline)
    model_scores = metrics(y, probability)

    observed = {
        metric: model_scores[metric] - baseline_scores[metric]
        for metric in model_scores
    }

    rng = np.random.default_rng(SEED)
    differences = {metric: [] for metric in observed}

    while len(differences["AUROC"]) < N_BOOTSTRAPS:
        index = rng.integers(0, len(y), size=len(y))
        y_sample = y[index]

        if np.unique(y_sample).size < 2:
            continue

        baseline_sample = metrics(y_sample, baseline[index])
        model_sample = metrics(y_sample, probability[index])

        for metric in differences:
            differences[metric].append(
                model_sample[metric] - baseline_sample[metric]
            )

    rows = []

    for metric, values in differences.items():
        values = np.asarray(values)
        low, high = np.quantile(values, [0.025, 0.975])

        p_value = 2 * min(
            np.mean(values <= 0),
            np.mean(values >= 0),
        )

        rows.append({
            "Model": name,
            "Reference": BASELINE,
            "Metric": metric,
            "Difference": observed[metric],
            "CI_low": low,
            "CI_high": high,
            "P_value": min(p_value, 1.0),
        })

    return rows


# Compare each candidate with logistic regression
results = []

for name, column in MODEL_COLUMNS.items():
    if name != BASELINE:
        results.extend(compare(name, data[column].to_numpy()))

comparisons = pd.DataFrame(results)


# Holm adjustment within each metric
comparisons["P_adjusted"] = np.nan

for metric in comparisons["Metric"].unique():
    rows = comparisons["Metric"] == metric

    comparisons.loc[rows, "P_adjusted"] = multipletests(
        comparisons.loc[rows, "P_value"],
        method="holm",
    )[1]

comparisons["Significant"] = comparisons["P_adjusted"] < 0.05


# Save results
comparisons.to_csv(
    RESULTS / "model_comparisons.csv",
    index=False,
)


# Output
print("\nStatistical Model Comparison")
print("=" * 95)

print(
    f"Reference: {BASELINE} | "
    f"Bootstrap resamples: {N_BOOTSTRAPS} | "
    "Holm-adjusted alpha: 0.05"
)

print()
print(comparisons.round(4).to_string(index=False))