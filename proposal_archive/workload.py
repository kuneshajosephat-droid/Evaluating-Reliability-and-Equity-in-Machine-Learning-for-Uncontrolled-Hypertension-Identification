"""Tune and evaluate NHANES models under equal BP-check capacity."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from run import SEED, cohort, load_component, preprocess

CAPACITIES = (0.20, 0.30, 0.50)
AXES = ("race_ethnicity", "sex", "age_group", "insurance")
SETTINGS = {
    "XGBoost": [
        {"max_depth": 1, "n_estimators": 200, "reg_lambda": 5},
        {"max_depth": 2, "n_estimators": 250, "reg_lambda": 5},
        {"max_depth": 3, "n_estimators": 300, "reg_lambda": 10},
    ],
    "Histogram boosting": [
        {"max_leaf_nodes": 3, "max_iter": 100, "min_samples_leaf": 25},
        {"max_leaf_nodes": 7, "max_iter": 120, "min_samples_leaf": 20},
        {"max_leaf_nodes": 15, "max_iter": 140, "min_samples_leaf": 30},
    ],
}


def load_data(folder, year):
    frame, _ = cohort(folder, year)
    waist = load_component(folder, year, "BMX", ["BMXWAIST"]).set_index("SEQN")
    frame = frame.join(waist.rename(columns={"BMXWAIST": "waist_cm"}), validate="one_to_one")
    frame["age_group"] = pd.cut(frame.age, [17, 39, 59, np.inf], labels=["18–39", "40–59", "60+"])
    return frame


def pipeline(family, race, waist, settings):
    prep = preprocess()
    name, transformer, columns = prep.transformers[0]
    prep.transformers[0] = (name, transformer, [*columns, "waist_cm"] if waist else columns)
    name, transformer, columns = prep.transformers[1]
    if not race:
        prep.transformers[1] = (name, transformer, [c for c in columns if c != "race_ethnicity"])
    if family == "Logistic regression":
        model = LogisticRegression(max_iter=1000)
    elif family == "XGBoost":
        model = XGBClassifier(**settings, learning_rate=.03, min_child_weight=10, subsample=.85,
                              colsample_bytree=.85, tree_method="hist", random_state=SEED, n_jobs=2)
    else:
        model = HistGradientBoostingClassifier(**settings, learning_rate=.05,
                                                random_state=SEED, early_stopping=False)
    return make_pipeline(prep, model)


def ranked_flags(frame, scores, capacity):
    # Reproducible random tie order generated without looking at outcomes or group.
    order = np.random.default_rng(SEED).permutation(len(frame))
    order = order[np.argsort(-scores[order], kind="stable")]
    flags = np.zeros(len(frame), dtype=bool)
    flags[order[:round(capacity * len(frame))]] = True
    return flags


def evaluate_flags(frame, flags):
    y = frame.uncontrolled.to_numpy(dtype=bool)
    detected = int((flags & y).sum())
    return {"n": len(y), "checks": int(flags.sum()), "positives": int(y.sum()),
            "detected": detected, "missed": int(y.sum()) - detected,
            "false_alerts": int((flags & ~y).sum()), "sensitivity": detected / y.sum()}


def group_rows(frame, flags, axis):
    for group, subset in frame.groupby(axis, observed=True, dropna=False):
        mask = frame.index.isin(subset.index)
        totals = evaluate_flags(subset, flags[mask]) if subset.uncontrolled.any() else None
        if totals and totals["positives"] >= 20:
            yield {"axis": axis, "group": group, **totals,
                   "specificity": (1 - totals["false_alerts"] / (totals["n"] - totals["positives"])
                                   if totals["n"] > totals["positives"] else np.nan)}


def cv_metrics(frame, folds, family, race, waist, settings):
    flags = {cap: np.zeros(len(frame), dtype=bool) for cap in CAPACITIES}
    for train_index, val_index in folds:
        train, val = frame.iloc[train_index], frame.iloc[val_index]
        fit = pipeline(family, race, waist, settings).fit(train, train.uncontrolled)
        scores = fit.predict_proba(val)[:, 1]
        for capacity in CAPACITIES:
            flags[capacity][val_index] = ranked_flags(val, scores, capacity)
    rows = []
    for cap, flagged in flags.items():
        group = list(group_rows(frame, flagged, "race_ethnicity"))
        rows.append({"capacity": cap, **evaluate_flags(frame, flagged),
                     "lowest_race_sensitivity": min(x["sensitivity"] for x in group)})
    return rows


def comparison_figure(all_rows, output):
    fig, (overall, equity) = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for name, data in all_rows.groupby("model", sort=False):
        overall.plot(data.checks / data.n, data.sensitivity, label=name)
        equity.plot(data.checks / data.n, data.lowest_race_sensitivity)
    for ax in (overall, equity):
        ax.plot([0, 1], [0, 1], "k--", alpha=.55, label="Random selection (expected)")
        ax.set(xlabel="Fraction receiving a BP check", xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2)
    overall.set_ylabel("Fraction of uncontrolled cases detected")
    equity.set_ylabel("Lowest sensitivity across race and ethnicity groups")
    handles, labels = overall.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Screening workload and uncontrolled case detection | NHANES 2021–2023")
    fig.tight_layout(rect=(0, .17, 1, .94))
    fig.savefig(output / "workload.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("workload_results"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    early, late = [load_data(args.data_dir, year) for year in (2017, 2021)]
    if len(early.index.intersection(late.index)):
        raise ValueError("Participant overlap between cycles.")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(early, early.uncontrolled))
    baseline = cv_metrics(early, folds, "Logistic regression", True, False, {})
    fits = [("Logistic regression", "Logistic regression", True, False, {})]
    tuning = [{"model": "Logistic regression", "configuration": 0, "parameters": "{}",
               "selected": True, **row} for row in baseline]
    for family, grid in SETTINGS.items():
        for race in (True, False):
            for waist in (False, True):
                name = f"{family}, {'with' if race else 'without'} race" + (" + waist" if waist else "")
                rows = [cv_metrics(early, folds, family, race, waist, params) for params in grid]
                # Rank configurations by the mean of overall and lowest-group sensitivity.
                def score(results):
                    return np.mean([(r["sensitivity"] + r["lowest_race_sensitivity"]) / 2
                                    for r in results])
                winner = max(range(len(grid)), key=lambda i: score(rows[i]))
                for i, results in enumerate(rows):
                    tuning.extend({"model": name, "configuration": i, "parameters": str(grid[i]),
                                   "selected": i == winner, "selection_score": score(results),
                                   **row} for row in results)
                fits.append((name, family, race, waist, grid[winner]))
                print(f"Selected {name}: {grid[winner]}", flush=True)
    pd.DataFrame(tuning).to_csv(args.output_dir / "earlier_cross_validation.csv", index=False)
    overall, groups, curves = [], [], []
    figure_models = {"Logistic regression", "XGBoost, with race", "XGBoost, without race",
                     "XGBoost, without race + waist", "Histogram boosting, without race + waist"}
    for name, family, race, waist, settings in fits:
        model = pipeline(family, race, waist, settings).fit(early, early.uncontrolled)
        scores = model.predict_proba(late)[:, 1]
        for cap in sorted(set(CAPACITIES) | set(np.linspace(0, 1, 101))):
            flags = ranked_flags(late, scores, cap)
            race_rows = list(group_rows(late, flags, "race_ethnicity"))
            rates = [row["sensitivity"] for row in race_rows]
            row = {"model": name, "capacity": cap, **evaluate_flags(late, flags),
                   "lowest_race_sensitivity": min(rates), "race_sensitivity_gap": max(rates) - min(rates)}
            if name in figure_models:
                curves.append(row)
            if cap in CAPACITIES:
                overall.append(row)
                groups.extend({"model": name, "capacity": cap, **group}
                              for axis in AXES for group in group_rows(late, flags, axis))
    for cap in CAPACITIES:
        k = round(cap * len(late))
        expected = k * late.uncontrolled.mean()
        overall.append({"model": "Random selection (expected)", "capacity": cap,
                        "n": len(late), "checks": k, "positives": late.uncontrolled.sum(),
                        "detected": expected, "missed": late.uncontrolled.sum() - expected,
                        "false_alerts": k - expected, "sensitivity": k / len(late)})
    for rows, filename in [(overall, "later_workload"), (groups, "later_subgroups"),
                           (curves, "workload_curves")]:
        pd.DataFrame(rows).to_csv(args.output_dir / f"{filename}.csv", index=False)
    pd.DataFrame({"cycle": [2017, 2021],
                  "waist_missing": [early.waist_cm.isna().sum(), late.waist_cm.isna().sum()],
                  "n": [len(early), len(late)]}).to_csv(args.output_dir / "waist_missingness.csv", index=False)
    comparison_figure(pd.DataFrame(curves), args.output_dir)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
