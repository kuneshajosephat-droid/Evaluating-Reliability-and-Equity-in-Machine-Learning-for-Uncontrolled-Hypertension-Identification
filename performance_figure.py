# Final test performance figure

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

results = pd.read_csv(RESULTS / "test_results.csv")

models = results["Model"]
y = range(len(models))

fig, axes = plt.subplots(
    2,
    1,
    figsize=(5, 6),
    sharey=True,
)

metrics = [
    ("AUROC", "(A) AUROC"),
    ("AUPRC", "(B) AUPRC"),
]

for ax, (metric, title) in zip(axes, metrics):
    values = results[metric]
    low = results[f"{metric}_low"]
    high = results[f"{metric}_high"]

    ax.errorbar(
        values,
        y,
        xerr=[values - low, high - values],
        fmt="o",
        capsize=3,
    )

    ax.set_title(title, loc="left")
    ax.set_xlabel(f"{metric} (95% CI)")
    ax.set_xlim(0, 1)
    ax.set_yticks(list(y))
    ax.set_yticklabels(models)
    ax.grid(axis="x", alpha=0.25)

fig.tight_layout()

fig.savefig(
    RESULTS / "test_performance.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    RESULTS / "test_performance.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print("\nPerformance figure saved")
print("=" * 45)
print("results/test_performance.png")
print("results/test_performance.pdf")