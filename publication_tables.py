# Publication tables from final analysis results

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def estimate_ci(row, metric):
    return (
        f"{row[metric]:.3f} "
        f"({row[f'{metric}_low']:.3f}-{row[f'{metric}_high']:.3f})"
    )


def mean_sd(row, metric):
    return f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"


# Table 1: cohort characteristics
table1 = pd.read_csv(
    RESULTS / "cohort_characteristics.csv"
)

table1.to_csv(
    RESULTS / "table1_cohort_characteristics.csv",
    index=False,
)


# Table 2: final test performance
test = pd.read_csv(
    RESULTS / "test_results.csv"
)

table2 = pd.DataFrame({
    "Model": test["Model"],
    "Threshold": test["Threshold"].map(lambda x: f"{x:.3f}"),
    "AUROC (95% CI)": test.apply(
        lambda row: estimate_ci(row, "AUROC"), axis=1
    ),
    "AUPRC (95% CI)": test.apply(
        lambda row: estimate_ci(row, "AUPRC"), axis=1
    ),
    "Brier (95% CI)": test.apply(
        lambda row: estimate_ci(row, "Brier"), axis=1
    ),
    "Sensitivity (95% CI)": test.apply(
        lambda row: estimate_ci(row, "Sensitivity"), axis=1
    ),
    "Specificity (95% CI)": test.apply(
        lambda row: estimate_ci(row, "Specificity"), axis=1
    ),
})

table2.to_csv(
    RESULTS / "table2_test_performance.csv",
    index=False,
)


# Table 3: statistical model comparison
comparison = pd.read_csv(
    RESULTS / "model_comparisons.csv"
)

table3 = comparison[
    [
        "Model",
        "Metric",
        "Difference",
        "CI_low",
        "CI_high",
        "P_adjusted",
    ]
].copy()


table3["Difference (95% CI)"] = table3.apply(
    lambda row: (
        f"{row['Difference']:.3f} "
        f"({row['CI_low']:.3f} to {row['CI_high']:.3f})"
    ),
    axis=1,
)


table3["Holm-adjusted p"] = table3["P_adjusted"].apply(
    lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
)

table3 = table3[
    [
        "Model",
        "Metric",
        "Difference (95% CI)",
        "Holm-adjusted p",
    ]
]

table3.to_csv(
    RESULTS / "table3_model_comparison.csv",
    index=False,
)


# Table S1: development robustness
robustness = pd.read_csv(
    RESULTS / "development_robustness.csv"
)

table_s1 = pd.DataFrame({
    "Model": robustness["Model"],
    "Runs": robustness["Runs"],
    "AUROC, mean ± SD": robustness.apply(
        lambda row: mean_sd(row, "AUROC"), axis=1
    ),
    "AUPRC, mean ± SD": robustness.apply(
        lambda row: mean_sd(row, "AUPRC"), axis=1
    ),
    "Brier, mean ± SD": robustness.apply(
        lambda row: mean_sd(row, "Brier"), axis=1
    ),
})

table_s1.to_csv(
    RESULTS / "tableS1_development_robustness.csv",
    index=False,
)


# Table S2: predictor analyses
# Table S2: predictor analyses
ablation = pd.read_csv(
    RESULTS / "ablation_results.csv"
)

# Align primary results with the main test
test = pd.read_csv(RESULTS / "test_results.csv")

for _, row in test.iterrows():
    primary = (
        (ablation["Variant"] == "Primary")
        & (ablation["Model"] == row["Model"])
    )

    for metric in ["Threshold", "Sensitivity", "Specificity"]:
        ablation.loc[primary, metric] = row[metric]


table_s2 = ablation[
    [
        "Variant",
        "Model",
        "AUROC",
        "AUPRC",
        "Brier",
        "Sensitivity",
        "Specificity",
        "Delta_AUROC",
        "Delta_AUPRC",
        "Delta_Brier",
    ]
].copy()

numeric_columns = table_s2.columns[2:]

table_s2[numeric_columns] = table_s2[
    numeric_columns
].round(3)

table_s2.to_csv(
    RESULTS / "tableS2_predictor_analysis.csv",
    index=False,
)



# Table S3: subgroup performance
subgroup = pd.read_csv(RESULTS / "subgroup_results.csv")

table_s3 = subgroup[
    ["Subgroup", "Level", "Model", "N", "Uncontrolled", "Prevalence"]
].copy()

table_s3["Prevalence"] = table_s3["Prevalence"].round(3)

for metric in ["AUROC", "AUPRC", "Sensitivity", "Specificity"]:
    table_s3[f"{metric} (95% CI)"] = subgroup.apply(
        lambda row: (
            f"{row[metric]:.3f} "
            f"({row[f'{metric}_low']:.3f} to {row[f'{metric}_high']:.3f})"
        ),
        axis=1,
    )

table_s3.to_csv(
    RESULTS / "tableS3_subgroup_performance.csv",
    index=False,
)


# Table S4: false-negative error analysis
errors = pd.read_csv(
    RESULTS / "error_summary.csv"
)

table_s4 = errors.copy()
table_s4["False_negative_rate"] = (
    table_s4["False_negative_rate"].round(3)
)

table_s4.to_csv(
    RESULTS / "tableS4_error_analysis.csv",
    index=False,
)


# Output
tables = {
    "Table 1. Cohort characteristics": table1,
    "Table 2. Final test performance": table2,
    "Table 3. Statistical model comparison": table3,
    "Table S1. Development robustness": table_s1,
    "Table S2. Predictor analyses": table_s2,
    "Table S3. Subgroup performance": table_s3,
    "Table S4. Error analysis": table_s4,
}

for title, table in tables.items():
    print(f"\n{title}")
    print("=" * 100)
    print(table.to_string(index=False))