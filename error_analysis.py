# Error analysis on the later-cycle test cohort

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

MODELS = {
    "Logistic Regression": "logistic_regression_pred",
    "Random Forest": "random_forest_pred",
    "XGBoost": "xgboost_pred",
    "LightGBM": "lightgbm_pred",
    "TabNet": "tabnet_pred",
    "TabPFN": "tabpfn_pred",
}

data = pd.read_csv(RESULTS / "test_predictions.csv")

data["age_group"] = pd.cut(
    data["age"],
    bins=[17, 44, 64, float("inf")],
    labels=["18-44", "45-64", "65+"],
)

subgroups = [
    "age_group",
    "sex",
    "race_ethnicity",
    "insurance",
    "medication",
]

summary = []
subgroup_errors = []


for model, column in MODELS.items():
    false_negative = (data["uncontrolled"] == 1) & (data[column] == 0)

    errors = data[false_negative]

    summary.append({
        "Model": model,
        "False_negatives": len(errors),
        "Uncontrolled": int(data["uncontrolled"].sum()),
        "False_negative_rate": len(errors) / data["uncontrolled"].sum(),
    })

    for subgroup in subgroups:
        counts = errors[subgroup].value_counts(dropna=False)

        for level, count in counts.items():
            subgroup_errors.append({
                "Model": model,
                "Subgroup": subgroup,
                "Level": level,
                "False_negatives": count,
            })


summary = pd.DataFrame(summary)
subgroup_errors = pd.DataFrame(subgroup_errors)

summary.to_csv(
    RESULTS / "error_summary.csv",
    index=False,
)

subgroup_errors.to_csv(
    RESULTS / "false_negatives_by_subgroup.csv",
    index=False,
)


print("\nError Analysis")
print("=" * 70)

display = summary.copy()
display["False_negative_rate"] = display["False_negative_rate"].round(3)

print(display.to_string(index=False))