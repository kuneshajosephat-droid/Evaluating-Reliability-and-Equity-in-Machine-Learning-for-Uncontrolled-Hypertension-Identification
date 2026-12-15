# Characteristics of development and test cohorts

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

cohorts = {
    "2017-March 2020": pd.read_csv(RESULTS / "cohort_2017_2020.csv"),
    "2021-2023": pd.read_csv(RESULTS / "cohort_2021_2023.csv"),
}

continuous = {
    "Age, years": "age",
    "BMI, kg/m²": "bmi",
    "Income-to-poverty ratio": "income_ratio",
    "Waist circumference, cm": "waist_cm",
}

categorical = {
    "Sex": "sex",
    "Race/ethnicity": "race_ethnicity",
    "Diabetes": "diabetes",
    "Smoking": "smoking",
    "Insurance": "insurance",
    "Medication use": "medication",
    "Usual source of care": "usual_care",
}


def median_iqr(series):
    values = series.dropna()
    q1, median, q3 = values.quantile([0.25, 0.50, 0.75])
    return f"{median:.1f} ({q1:.1f}-{q3:.1f})"


def n_percent(series, value):
    observed = series.notna().sum()
    n = (series == value).sum()
    return f"{n:,} ({100 * n / observed:.1f}%)"


rows = [{
    "Characteristic": "Participants, N",
    **{name: f"{len(data):,}" for name, data in cohorts.items()},
}]

rows.append({
    "Characteristic": "Uncontrolled hypertension, n (%)",
    **{
        name: n_percent(data["uncontrolled"], 1)
        for name, data in cohorts.items()
    },
})


# Continuous characteristics
for label, column in continuous.items():
    rows.append({
        "Characteristic": f"{label}, median (IQR)",
        **{
            name: median_iqr(data[column])
            for name, data in cohorts.items()
        },
    })

    missing = {
        name: int(data[column].isna().sum())
        for name, data in cohorts.items()
    }

    if any(missing.values()):
        rows.append({
            "Characteristic": f"{label}, missing",
            **{
                name: f"{missing[name]:,}"
                for name in cohorts
            },
        })


# Categorical characteristics
for label, column in categorical.items():
    levels = pd.concat(
        [data[column] for data in cohorts.values()]
    ).dropna().unique()

    for level in levels:
        rows.append({
            "Characteristic": f"{label}: {level}, n (%)",
            **{
                name: n_percent(data[column], level)
                for name, data in cohorts.items()
            },
        })

    missing = {
        name: int(data[column].isna().sum())
        for name, data in cohorts.items()
    }

    if any(missing.values()):
        rows.append({
            "Characteristic": f"{label}, missing",
            **{
                name: f"{missing[name]:,}"
                for name in cohorts
            },
        })


table = pd.DataFrame(rows)

table.to_csv(
    RESULTS / "cohort_characteristics.csv",
    index=False,
)


print("\nCohort Characteristics")
print("=" * 100)
print(table.to_string(index=False))