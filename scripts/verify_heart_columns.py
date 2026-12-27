"""Check the meaning of every code in heart.csv against the original UCI Cleveland file.

Run: python scripts/verify_heart_columns.py [path or URL of processed.cleveland.data]
"""

import sys
from pathlib import Path

import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)
UCI_COLUMNS = [
    *["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach"],
    *["exang", "oldpeak", "slope", "ca", "thal", "num"],
]
MATCH_ON = ["age", "sex", "trestbps", "chol", "thalach", "oldpeak", "exang"]
MISSING = -1
# code in heart.csv -> code documented by UCI (num > 0 means heart disease)
EXPECTED = {
    "cp": {0: 4, 1: 2, 2: 3, 3: 1},
    "fbs": {0: 0, 1: 1},
    "restecg": {0: 2, 1: 0, 2: 1},
    "slope": {0: 3, 1: 2, 2: 1},
    "ca": {0: 0, 1: 1, 2: 2, 3: 3, 4: MISSING},
    "thal": {0: MISSING, 1: 6, 2: 3, 3: 7},
    "target": {0: 1, 1: 0},
}


def main() -> int:
    source = sys.argv[1] if len(sys.argv) > 1 else UCI_URL
    original = pd.read_csv(source, names=UCI_COLUMNS, na_values="?").fillna(MISSING)
    original["target"] = (original.pop("num") > 0).astype(int)
    csv = Path(__file__).parent.parent / "documents" / "heart.csv"
    ours = pd.read_csv(csv).drop_duplicates()

    matched = ours.merge(original, on=MATCH_ON, suffixes=("", "_uci"))
    print(f"Matched {len(matched)} of {len(ours)} distinct rows")
    ok = len(matched) == len(ours)
    for column, mapping in EXPECTED.items():
        agree = int((matched[column].map(mapping) == matched[f"{column}_uci"]).sum())
        ok &= agree == len(matched)
        print(f"{column:8} {agree}/{len(matched)} rows agree")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
