# Distribution summaries for continuous cohort characteristics

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

cohorts = {
    "2017-March 2020": pd.read_csv(
        RESULTS / "cohort_2017_2020.csv"
    ),
    "2021-2023": pd.read_csv(
        RESULTS / "cohort_2021_2023.csv"
    ),
}

variables = {
    "Age": "age",
    "BMI": "bmi",
    "Income-to-poverty ratio": "income_ratio",
    "Waist circumference": "waist_cm",
}

rows = []

for cohort, data in cohorts.items():
    for label, column in variables.items():
        values = data[column].dropna()

        rows.append({
            "Cohort": cohort,
            "Variable": label,
            "N": len(values),
            "Missing": data[column].isna().sum(),
            "Mean": values.mean(),
            "SD": values.std(),
            "Median": values.median(),
            "Q1": values.quantile(0.25),
            "Q3": values.quantile(0.75),
            "Min": values.min(),
            "Max": values.max(),
            "Skewness": values.skew(),
        })

summary = pd.DataFrame(rows)

summary.to_csv(
    RESULTS / "continuous_distributions.csv",
    index=False,
)

print("\nContinuous Variable Distributions")
print("=" * 120)
print(summary.round(2).to_string(index=False))