"""Generate submission from saved predictions.

Usage:
    source .venv/Scripts/activate
    python src/make_submission.py --input data/processed/p0_best_test_preds.npy --output submissions/best_lightgbm.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import DATA_RAW, SUBMISSIONS_DIR, TARGET_COL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/p0_best_test_preds.npy")
    parser.add_argument("--output", default="submissions/best_lightgbm.csv")
    args = parser.parse_args()

    test = pd.read_csv(DATA_RAW / "test.csv")
    preds = np.load(args.input)

    train = pd.read_csv(DATA_RAW / "train.csv")
    le = LabelEncoder()
    le.fit(train[TARGET_COL])

    submission = pd.DataFrame({
        "id": test["id"],
        TARGET_COL: le.inverse_transform(np.argmax(preds, axis=1)),
    })
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Submission saved to: {args.output}")
    print(submission.head())


if __name__ == "__main__":
    main()
