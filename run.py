"""Identify current uncontrolled hypertension in two public NHANES cycles."""
import argparse
import math
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 6670
NUMERIC = ["age", "bmi", "income_ratio"]
CATEGORICAL = ["sex", "race_ethnicity", "diabetes", "smoking", "insurance", "medication", "usual_care"]
FEATURES = NUMERIC + CATEGORICAL
YES_NO = {1: "Yes", 2: "No"}
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
        4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other / multiracial"}
SBP = [f"BPXOSY{i}" for i in range(1, 4)]
DBP = [f"BPXODI{i}" for i in range(1, 4)]


def load_component(folder, year, component, columns):
    stem = f"P_{component}" if year == 2017 else f"{component}_L"
    path = folder / f"{stem}.xpt"
    if not path.exists():
        url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{stem}.xpt"
        with urlopen(url, timeout=45) as response, tempfile.NamedTemporaryFile(
            dir=folder, delete=False
        ) as temporary:
            shutil.copyfileobj(response, temporary)
        downloaded = Path(temporary.name)
        try:
            frame = pd.read_sas(downloaded, format="xport")
            frame[["SEQN", *columns]]  # Validate the download before caching it.
            downloaded.replace(path)
        finally:
            downloaded.unlink(missing_ok=True)
    else:
        frame = pd.read_sas(path, format="xport")
    result = frame[["SEQN", *columns]].copy()
    if result.SEQN.isna().any() or result.SEQN.duplicated().any():
        raise ValueError(f"{stem} must contain one row per participant")
    result["SEQN"] = result.SEQN.astype(int)
    print(f"  {stem:<8} {len(result):>6,} records")
    return result


def cohort(folder, year):
    medication = ["BPQ040A", "BPQ050A"] if year == 2017 else ["BPQ150"]
    components = {
        "DEMO": ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "INDFMPIR"],
        "BPQ": ["BPQ020", *medication], "BPXO": SBP + DBP,
        "BMX": ["BMXBMI"], "DIQ": ["DIQ010"], "SMQ": ["SMQ020", "SMQ040"],
        "HIQ": ["HIQ011"], "HUQ": ["HUQ030"],
    }
    print(f"Loading CDC XPT components | {year} release")
    merged = load_component(folder, year, "DEMO", components["DEMO"])
    counts = {"release": year, "all_participants": len(merged)}
    for component, columns in list(components.items())[1:]:
        merged = merged.merge(load_component(folder, year, component, columns),
                              on="SEQN", how="left", validate="one_to_one")
    adults = merged.loc[merged.RIDAGEYR.ge(18)]
    diagnosed = adults.loc[adults.BPQ020.eq(1)].copy()
    pressure = diagnosed[SBP + DBP].where(diagnosed[SBP + DBP].gt(0))
    systolic = pressure[SBP].mean(axis=1)
    diastolic = pressure[DBP].mean(axis=1)
    valid = systolic.notna() & diastolic.notna()
    d = diagnosed.loc[valid]
    target = (systolic.loc[valid].ge(130) | diastolic.loc[valid].ge(80)).astype(int)
    if year == 2017:
        med = d.BPQ050A.mask(d.BPQ040A.eq(2) & d.BPQ050A.isna(), 2)
    else:
        med = d.BPQ150
    smoking = d.SMQ040.map({1: "Current", 2: "Current", 3: "Former"}).where(d.SMQ020.eq(1))
    smoking = smoking.mask(d.SMQ020.eq(2), "Never")
    result = pd.DataFrame({
        "SEQN": d.SEQN, "age": d.RIDAGEYR, "bmi": d.BMXBMI, "income_ratio": d.INDFMPIR,
        "sex": d.RIAGENDR.map({1: "Male", 2: "Female"}),
        "race_ethnicity": d.RIDRETH3.map(RACE),
        "diabetes": d.DIQ010.map({**YES_NO, 3: "Borderline"}),
        "smoking": smoking, "insurance": d.HIQ011.map(YES_NO),
        "medication": med.map(YES_NO), "usual_care": d.HUQ030.map({**YES_NO, 3: "Yes"}),
        "uncontrolled": target,
    }).set_index("SEQN").sort_index()
    counts.update(adults=len(adults), reported_diagnosis=len(diagnosed),
                  eligible=len(result), uncontrolled=int(target.sum()))
    print(f"  Adults {len(adults):,} | diagnosed {len(diagnosed):,} | with BP {len(result):,}")
    print(f"  Uncontrolled {target.sum():,}/{len(result):,} ({target.mean():.1%})")
    return result, counts


def preprocess():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         CATEGORICAL),
    ])


def threshold_for_specificity(y, probability, minimum=0.80):
    fpr, tpr, thresholds = roc_curve(y, probability, drop_intermediate=False)
    eligible = np.flatnonzero(1 - fpr >= minimum - 1e-12)
    return float(thresholds[eligible[np.argmax(tpr[eligible])]])


def wilson(success, total):
    if total == 0:
        return np.nan, np.nan
    rate = success / total
    z = 1.96
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total) / denominator
    return max(0, center - margin), min(1, center + margin)


def evaluate(y, probability, threshold):
    tn, fp, fn, tp = confusion_matrix(y, probability >= threshold, labels=[0, 1]).ravel()
    positives, negatives = tp + fn, tn + fp
    both_classes = positives > 0 and negatives > 0
    low, high = wilson(tp, positives)
    spec_low, spec_high = wilson(tn, negatives)
    return {
        "n": len(y), "positive": positives, "negative": negatives, "prevalence": y.mean(),
        "auroc": roc_auc_score(y, probability) if both_classes else np.nan,
        "auprc_ap": average_precision_score(y, probability) if both_classes else np.nan,
        "brier": brier_score_loss(y, probability, pos_label=1),
        "sensitivity": tp / positives if positives else np.nan,
        "sensitivity_ci_low": low, "sensitivity_ci_high": high,
        "specificity": tn / negatives if negatives else np.nan,
        "specificity_ci_low": spec_low, "specificity_ci_high": spec_high,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "threshold": threshold,
    }


def plot_results(predictions, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for row, split in enumerate(["validation", "temporal_test"]):
        roc_ax, cal_ax = axes[row]
        for ax in (roc_ax, cal_ax):
            ax.plot([0, 1], [0, 1], "--", color="0.65", linewidth=1)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.2)
        for name, (y, p) in predictions[split].items():
            fpr, tpr, _ = roc_curve(y, p)
            roc_ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})")
            observed, predicted = calibration_curve(y, p, n_bins=6, strategy="quantile")
            cal_ax.plot(predicted, observed, "o-", label=name, markersize=4)
        label = "2017–Mar 2020 validation" if row == 0 else "2021–2023 temporal test"
        roc_ax.set(title=label + " | ROC", xlabel="False-positive rate", ylabel="Sensitivity")
        cal_ax.set(title=label + " | Calibration", xlabel="Mean predicted probability",
                   ylabel="Observed uncontrolled fraction")
        roc_ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Identifying uncontrolled hypertension in NHANES", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output / "performance.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    development, dev_counts = cohort(args.data_dir, 2017)
    temporal, test_counts = cohort(args.data_dir, 2021)
    train, validation = train_test_split(development, test_size=0.25, random_state=SEED,
                                         stratify=development.uncontrolled)
    splits = {"train": train, "validation": validation, "temporal_test": temporal}
    identifiers = [set(frame.index) for frame in splits.values()]
    if len(set.union(*identifiers)) != sum(map(len, identifiers)):
        raise ValueError("A participant ID appears in multiple partitions")
    print("\nPreprocessing | 10 predictors; BP readings used only for labels")
    print("All transformers fit on training participants only.")
    for name, frame in splits.items():
        print(f"  {name:<14} n={len(frame):>4,} | uncontrolled={frame.uncontrolled.mean():.1%}")
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=15,
                                                 random_state=SEED, n_jobs=2),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=7,
                                                             learning_rate=0.05, random_state=SEED),
    }
    overall, subgroups, errors = [], [], []
    predictions = {"validation": {}, "temporal_test": {}}
    for name, model in models.items():
        print(f"\nTraining | {name}")
        fitted = make_pipeline(preprocess(), model).fit(train[FEATURES], train.uncontrolled)
        val_prob = fitted.predict_proba(validation[FEATURES])[:, 1]
        threshold = threshold_for_specificity(validation.uncontrolled, val_prob)
        for split in predictions:
            frame = splits[split]
            y = frame.uncontrolled
            prob = val_prob if split == "validation" else fitted.predict_proba(frame[FEATURES])[:, 1]
            predictions[split][name] = (y, prob)
            metrics = evaluate(y, prob, threshold)
            overall.append({"model": name, "split": split, **metrics})
            print(f"  {split:<13} AUROC {metrics['auroc']:.3f} | AP {metrics['auprc_ap']:.3f}"
                  f" | Brier {metrics['brier']:.3f}")
            print(f"  {'':13} Sens. {metrics['sensitivity']:.3f} | Spec. {metrics['specificity']:.3f}"
                  f" | missed positives {metrics['fn']}")
            if split != "temporal_test":
                continue
            groups = frame[["sex", "race_ethnicity"]].assign(
                age_group=pd.cut(frame.age, [17, 39, 59, np.inf], labels=["18–39", "40–59", "60+"]))
            for axis in groups:
                for value in groups[axis].dropna().unique():
                    mask = groups[axis].eq(value)
                    labels = y[mask]
                    enough = labels.sum() >= 20 and labels.eq(0).sum() >= 20
                    record = {"model": name, "axis": axis, "group": value, "n": len(labels),
                              "positive": int(labels.sum()), "negative": int(labels.eq(0).sum()),
                              "estimate_reported": enough}
                    if enough:
                        record.update(evaluate(labels, prob[mask.to_numpy()], threshold))
                    subgroups.append(record)
            missed = (y == 1) & (prob < threshold)
            detected = (y == 1) & (prob >= threshold)
            for variable, values in frame.assign(age_group=groups.age_group)[
                ["age_group", "sex", "race_ethnicity", "medication"]].items():
                for value in values.astype(object).fillna("Missing").unique():
                    mask = values.astype(object).fillna("Missing").eq(value)
                    errors.append({"model": name, "variable": variable, "group": value,
                                   "missed": int((mask & missed).sum()),
                                   "detected": int((mask & detected).sum())})
    for filename, rows in [("metrics", overall), ("subgroups", subgroups),
                           ("positive_errors", errors), ("cohort_flow", [dev_counts, test_counts])]:
        pd.DataFrame(rows).to_csv(args.output_dir / f"{filename}.csv", index=False)
    pd.DataFrame({name: frame[FEATURES].isna().mean() for name, frame in splits.items()}).to_csv(
        args.output_dir / "missingness.csv", index_label="feature")
    plot_results(predictions, args.output_dir)
    print(f"\nWrote metrics, error analysis and figure to {args.output_dir.resolve()}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
