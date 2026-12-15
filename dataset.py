"Build the NHANES cohorts used in the hypertension study."

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("../data")
OUTPUT_DIR = Path("results")

SBP_COLUMNS = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
DBP_COLUMNS = ["BPXODI1", "BPXODI2", "BPXODI3"]


def read_nhanes_file(filename, columns):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing NHANES file: {path}")

    data = pd.read_sas(path, format="xport")

    needed = ["SEQN"] + columns
    missing = [column for column in needed if column not in data.columns]

    if missing:
        raise ValueError(f"{filename} is missing columns: {missing}")

    data = data[needed].copy()
    data["SEQN"] = data["SEQN"].astype(int)

    if data["SEQN"].duplicated().any():
        raise ValueError(f"Duplicate participant IDs found in {filename}")

    return data


FILES = {
    "2017-2020": {
        "DEMO": (
            "P_DEMO.xpt",
            [
                "RIDAGEYR",
                "RIDSTATR",
                "RIAGENDR",
                "RIDRETH3",
                "INDFMPIR",
                "WTMECPRP",
                "SDMVSTRA",
                "SDMVPSU",
            ],
        ),
        "BPQ": (
            "P_BPQ.xpt",
            ["BPQ020", "BPQ040A", "BPQ050A"],
        ),
        "BPXO": (
            "P_BPXO.xpt",
            SBP_COLUMNS + DBP_COLUMNS,
        ),
        "BMX": (
            "P_BMX.xpt",
            ["BMXBMI", "BMXWAIST"],
        ),
        "DIQ": (
            "P_DIQ.xpt",
            ["DIQ010"],
        ),
        "SMQ": (
            "P_SMQ.xpt",
            ["SMQ020", "SMQ040"],
        ),
        "HIQ": (
            "P_HIQ.xpt",
            ["HIQ011"],
        ),
        "HUQ": (
            "P_HUQ.xpt",
            ["HUQ030"],
        ),
    },

    "2021-2023": {
        "DEMO": (
            "DEMO_L.xpt",
            [
                "RIDAGEYR",
                "RIDSTATR",
                "RIAGENDR",
                "RIDRETH3",
                "INDFMPIR",
                "WTMEC2YR",
                "SDMVSTRA",
                "SDMVPSU",
            ],
        ),
        "BPQ": (
            "BPQ_L.xpt",
            ["BPQ020", "BPQ150"],
        ),
        "BPXO": (
            "BPXO_L.xpt",
            SBP_COLUMNS + DBP_COLUMNS,
        ),
        "BMX": (
            "BMX_L.xpt",
            ["BMXBMI", "BMXWAIST"],
        ),
        "DIQ": (
            "DIQ_L.xpt",
            ["DIQ010"],
        ),
        "SMQ": (
            "SMQ_L.xpt",
            ["SMQ020", "SMQ040"],
        ),
        "HIQ": (
            "HIQ_L.xpt",
            ["HIQ011"],
        ),
        "HUQ": (
            "HUQ_L.xpt",
            ["HUQ030"],
        ),
    },
}


RACE_LABELS = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other or multiracial",
}


def merge_cycle(cycle):
    files = FILES[cycle]

    demo_file, demo_columns = files["DEMO"]
    data = read_nhanes_file(demo_file, demo_columns)

    for component in ["BPQ", "BPXO", "BMX", "DIQ", "SMQ", "HIQ", "HUQ"]:
        filename, columns = files[component]
        component_data = read_nhanes_file(filename, columns)

        data = data.merge(
            component_data,
            on="SEQN",
            how="left",
            validate="one_to_one",
        )

    return data


def make_cohort(cycle):
    data = merge_cycle(cycle)

    flow = []
    flow.append({
        "cycle": cycle,
        "stage": "Full release",
        "n": len(data),
    })

    # Adults only.
    data = data.loc[data["RIDAGEYR"] >= 18].copy()

    flow.append({
        "cycle": cycle,
        "stage": "Age 18 or older",
        "n": len(data),
    })

    # Participants interviewed and examined in the MEC.
    data = data.loc[data["RIDSTATR"] == 2].copy()

    flow.append({
        "cycle": cycle,
        "stage": "MEC examined",
        "n": len(data),
    })

    # Prior hypertension diagnosis.
    data = data.loc[data["BPQ020"] == 1].copy()

    flow.append({
        "cycle": cycle,
        "stage": "Reported hypertension diagnosis",
        "n": len(data),
    })

    # Use positive BP values only.
    systolic_readings = data[SBP_COLUMNS].where(
        data[SBP_COLUMNS] > 0
    )
    diastolic_readings = data[DBP_COLUMNS].where(
        data[DBP_COLUMNS] > 0
    )

    data["valid_sbp_readings"] = systolic_readings.notna().sum(axis=1)
    data["valid_dbp_readings"] = diastolic_readings.notna().sum(axis=1)

    data["mean_sbp"] = systolic_readings.mean(axis=1)
    data["mean_dbp"] = diastolic_readings.mean(axis=1)

    valid_bp = (
        data["mean_sbp"].notna()
        & data["mean_dbp"].notna()
    )

    data = data.loc[valid_bp].copy()

    flow.append({
        "cycle": cycle,
        "stage": "Valid systolic and diastolic BP",
        "n": len(data),
    })

    # Outcome.
    data["uncontrolled"] = (
        (data["mean_sbp"] >= 130)
        | (data["mean_dbp"] >= 80)
    ).astype(int)

    # Harmonise current hypertension medication use.
    if cycle == "2017-2020":
        medication = data["BPQ050A"].copy()

        # BPQ050A can be structurally missing when the participant
        # reported never being told to take prescribed medication.
        medication = medication.mask(
            (data["BPQ040A"] == 2) & medication.isna(),
            2,
        )

        data["mec_weight"] = data["WTMECPRP"]

    else:
        medication = data["BPQ150"].copy()
        data["mec_weight"] = data["WTMEC2YR"]

    # Harmonised predictors.
    data["age"] = data["RIDAGEYR"]

    data["sex"] = data["RIAGENDR"].map({
        1: "Male",
        2: "Female",
    })

    data["race_ethnicity"] = data["RIDRETH3"].map(RACE_LABELS)

    data["bmi"] = data["BMXBMI"]
    data["waist_cm"] = data["BMXWAIST"]
    data["income_ratio"] = data["INDFMPIR"]

    data["diabetes"] = data["DIQ010"].map({
        1: "Yes",
        2: "No",
        3: "Borderline",
    })

    smoking = pd.Series(np.nan, index=data.index, dtype=object)

    smoking.loc[data["SMQ020"] == 2] = "Never"

    smoking.loc[
        (data["SMQ020"] == 1)
        & data["SMQ040"].isin([1, 2])
    ] = "Current"

    smoking.loc[
        (data["SMQ020"] == 1)
        & (data["SMQ040"] == 3)
    ] = "Former"

    data["smoking"] = smoking

    data["insurance"] = data["HIQ011"].map({
        1: "Yes",
        2: "No",
    })

    data["medication"] = medication.map({
        1: "Yes",
        2: "No",
    })

    data["usual_care"] = data["HUQ030"].map({
        1: "Yes",
        2: "No",
        3: "Yes",
    })

    # Keep BP readings for outcome verification only.
    # They will not be used as model predictors.
    keep = [
        "SEQN",
        "age",
        "sex",
        "race_ethnicity",
        "bmi",
        "waist_cm",
        "income_ratio",
        "diabetes",
        "smoking",
        "insurance",
        "medication",
        "usual_care",
        "mean_sbp",
        "mean_dbp",
        "valid_sbp_readings",
        "valid_dbp_readings",
        "uncontrolled",
        "mec_weight",
        "SDMVSTRA",
        "SDMVPSU",
    ]

    cohort = data[keep].copy()
    cohort = cohort.sort_values("SEQN").reset_index(drop=True)

    return cohort, flow


def describe_cohort(cohort, cycle):
    n = len(cohort)
    uncontrolled = int(cohort["uncontrolled"].sum())

    print(f"\n{cycle}")
    print("-" * len(cycle))
    print(f"Analytical cohort: {n:,}")
    print(
        f"Uncontrolled: {uncontrolled:,} "
        f"({uncontrolled / n:.1%})"
    )

    print(
        f"Mean SBP: {cohort['mean_sbp'].mean():.1f} mm Hg"
    )
    print(
        f"Mean DBP: {cohort['mean_dbp'].mean():.1f} mm Hg"
    )


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    earlier, earlier_flow = make_cohort("2017-2020")
    later, later_flow = make_cohort("2021-2023")

    # Participant IDs must not occur in both releases.
    overlap = set(earlier["SEQN"]) & set(later["SEQN"])

    if overlap:
        raise ValueError(
            f"{len(overlap)} participant IDs occur in both cycles"
        )

    describe_cohort(earlier, "NHANES 2017-March 2020")
    describe_cohort(later, "NHANES August 2021-August 2023")

    flow = pd.DataFrame(earlier_flow + later_flow)

    flow.to_csv(
        OUTPUT_DIR / "cohort_flow.csv",
        index=False,
    )

    earlier.to_csv(
        OUTPUT_DIR / "cohort_2017_2020.csv",
        index=False,
    )

    later.to_csv(
        OUTPUT_DIR / "cohort_2021_2023.csv",
        index=False,
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "cohort_flow.csv")
    print(OUTPUT_DIR / "cohort_2017_2020.csv")
    print(OUTPUT_DIR / "cohort_2021_2023.csv")


if __name__ == "__main__":
    main()