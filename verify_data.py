from pathlib import Path
import pandas as pd

DATA_DIR = Path("../data")

checks = {
    "P_SMQ.xpt": ["SMQ020", "SMQ040"],
    "SMQ_L.xpt": ["SMQ020", "SMQ040"],
    "P_HIQ.xpt": ["HIQ011"],
    "HIQ_L.xpt": ["HIQ011"],
    "P_HUQ.xpt": ["HUQ030"],
    "HUQ_L.xpt": ["HUQ030"],
    "P_BPQ.xpt": ["BPQ020", "BPQ040A", "BPQ050A"],
    "BPQ_L.xpt": ["BPQ020", "BPQ150"],
}

for filename, variables in checks.items():
    path = DATA_DIR / filename
    data = pd.read_sas(path, format="xport")

    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    for variable in variables:
        print(f"\n{variable}")
        print(
            data[variable]
            .value_counts(dropna=False)
            .sort_index()
            .to_string()
        )
        