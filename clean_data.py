# Inspect data quality 


from pathlib import Path
import pandas as pd


RESULTS = Path("results")

FILES = {
    "2017-2020": RESULTS / "cohort_2017_2020.csv",
    "2021-2023": RESULTS / "cohort_2021_2023.csv",
}

NUMERIC = [
    "age",
    "bmi",
    "waist_cm",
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

PREDICTORS = NUMERIC + CATEGORICAL

missing_results = []
range_results = []
category_results = []


for cycle, file in FILES.items():

    data = pd.read_csv(file)

    print(f"\n{'=' * 55}")
    print(cycle)
    print("=" * 55)

    # 1. Participant count
    print(f"Participants: {len(data):,}")

    # 2. Duplicate participants
    duplicates = data["SEQN"].duplicated().sum()
    print(f"Duplicate SEQN: {duplicates}")

    if duplicates > 0:
        raise ValueError(
            f"{cycle} contains duplicate participant IDs."
        )

    # 3. Data types
    print("\nData types")

    for column in ["SEQN", *PREDICTORS, "uncontrolled"]:
        print(f"{column:<18} {data[column].dtype}")

    # Confirm that the outcome is binary
    outcome_values = set(data["uncontrolled"].dropna().unique())

    if not outcome_values.issubset({0, 1}):
        raise ValueError(
            f"Unexpected outcome values in {cycle}: {outcome_values}"
        )

    # 4. Missing values
    print("\nMissing values")

    for column in PREDICTORS:

        missing = int(data[column].isna().sum())
        percent = 100 * missing / len(data)

        print(
            f"{column:<18} "
            f"{missing:>4} ({percent:>5.1f}%)"
        )

        missing_results.append({
            "cycle": cycle,
            "variable": column,
            "n": len(data),
            "missing": missing,
            "missing_percent": percent,
        })

    # 5. Numeric ranges
    print("\nNumeric ranges")

    for column in NUMERIC:

        minimum = data[column].min()
        maximum = data[column].max()

        print(
            f"{column:<18} "
            f"{minimum:.2f} to {maximum:.2f}"
        )

        range_results.append({
            "cycle": cycle,
            "variable": column,
            "minimum": minimum,
            "maximum": maximum,
        })

    # 6. Categorical distributions
    print("\nCategorical distributions")

    for column in CATEGORICAL:

        counts = data[column].value_counts(
            dropna=False
        )

        print(f"\n{column}")
        print(counts.to_string())

        for category, count in counts.items():

            category_results.append({
                "cycle": cycle,
                "variable": column,
                "category": category,
                "count": count,
            })


# Save the audit results

pd.DataFrame(missing_results).to_csv(
    RESULTS / "predictor_missingness.csv",
    index=False,
)

pd.DataFrame(range_results).to_csv(
    RESULTS / "predictor_ranges.csv",
    index=False,
)

pd.DataFrame(category_results).to_csv(
    RESULTS / "predictor_categories.csv",
    index=False,
)

print("\nSaved data-quality checks to results.")