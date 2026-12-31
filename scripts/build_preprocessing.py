"""Rebuild the training preprocessing and test fixtures from the UCI dataset.

The original project published the model but not its scaler. This repeats the
documented preprocessing (drop duplicates, drop Region and BounceRates, one-hot
encode, stratified 80/20 split with seed 42, standardize) and writes the column
order and scaler statistics the app needs. No model is trained.

Usage:
    python -m scripts.build_preprocessing data/online_shoppers_intention.csv \
        [--verify path/to/original/X_train.csv]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
NUMERIC = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "ExitRates", "PageValues", "SpecialDay",
]
CATEGORICAL = ["Month", "VisitorType", "OperatingSystems", "Browser", "TrafficType"]


def encode(sessions):
    features = sessions[NUMERIC].copy()
    features["Weekend"] = sessions["Weekend"].astype(int)
    features["IsHolidaySeason"] = sessions["Month"].isin(["Nov", "Dec"]).astype(int)
    dummies = pd.get_dummies(
        sessions[CATEGORICAL], columns=CATEGORICAL, drop_first=True, dtype=int
    )
    return pd.concat([features, dummies], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--verify", type=Path, help="original X_train.csv to compare with")
    args = parser.parse_args()

    sessions = pd.read_csv(args.dataset).drop_duplicates().reset_index(drop=True)
    features = encode(sessions)
    train, holdout = train_test_split(
        features, test_size=0.2, random_state=42, stratify=sessions["Revenue"]
    )
    scaler = StandardScaler().fit(train[NUMERIC])
    train_scaled = train.astype(float)
    train_scaled[NUMERIC] = scaler.transform(train[NUMERIC])

    if args.verify:
        original = pd.read_csv(args.verify).astype(float)
        if list(original.columns) != list(train_scaled.columns):
            raise SystemExit("Column order differs from the original X_train.csv")
        difference = np.abs(original.to_numpy() - train_scaled.to_numpy()).max()
        if difference > 1e-9:
            raise SystemExit(f"Values differ from the original by up to {difference}")
        print(f"Matches the original X_train.csv (max difference {difference:.1e})")

    preprocessing = {
        "feature_columns": list(features.columns),
        "scaler": {
            column: {"mean": float(mean), "scale": float(deviation)}
            for column, mean, deviation in zip(NUMERIC, scaler.mean_, scaler.scale_)
        },
    }
    (ROOT / "purchase_intent" / "preprocessing.json").write_text(
        json.dumps(preprocessing, indent=2) + "\n", encoding="utf-8"
    )

    fixtures = ROOT / "tests" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    columns = NUMERIC + ["Weekend"] + CATEGORICAL + ["Revenue"]
    sessions.loc[holdout.index, columns].to_csv(fixtures / "holdout_sessions.csv", index=False)
    print(f"Wrote preprocessing.json and {len(holdout)} held-out sessions")


if __name__ == "__main__":
    main()
