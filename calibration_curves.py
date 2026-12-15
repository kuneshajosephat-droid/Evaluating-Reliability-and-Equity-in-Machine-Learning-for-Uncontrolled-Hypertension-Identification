# Calibration curves for the later-cycle test cohort

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import calibration_curve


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

predictions = pd.read_csv(RESULTS / "test_predictions.csv")
test_results = pd.read_csv(RESULTS / "test_results.csv")

y = predictions["uncontrolled"]
calibration_rows = []


fig, axes = plt.subplots(
    2,
    3,
    figsize=(10, 5),
    sharex=True,
    sharey=True,
)
for i, (ax, (model, column)) in enumerate(
    zip(axes.flat, MODEL_COLUMNS.items())
):
    observed, predicted = calibration_curve(
        y,
        predictions[column],
        n_bins=10,
        strategy="quantile",
    )

    for bin_number, (mean_predicted, fraction_positive) in enumerate(
        zip(predicted, observed),
        start=1,
    ):
        calibration_rows.append({
            "Model": model,
            "Bin": bin_number,
            "Mean_predicted": mean_predicted,
            "Observed_proportion": fraction_positive,
        })

    stats = test_results.loc[
        test_results["Model"] == model
    ].iloc[0]

    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot(predicted, observed, marker="o")

    ax.set_title(f"({chr(65 + i)}) {model}", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.05,
        0.90,
        (
            f"Intercept = {stats['Calibration_intercept']:.2f}\n"
            f"Slope = {stats['Calibration_slope']:.2f}"
        ),
        transform=ax.transAxes,
        va="top",
    )

fig.supxlabel("Mean predicted probability")
fig.supylabel("Observed proportion uncontrolled")
fig.tight_layout()

fig.savefig(
    RESULTS / "calibration_curves.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    RESULTS / "calibration_curves.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# Save the plotted calibration points
pd.DataFrame(calibration_rows).to_csv(
    RESULTS / "calibration_points.csv",
    index=False,
)


print("\nCalibration curves saved")
print("=" * 45)
print("results/calibration_curves.png")
print("results/calibration_curves.pdf")
print("results/calibration_points.csv")