"""Audit the credit-card fraud CSV and report a reproducible stratified split.

The source CSV is intentionally kept outside Git. This script only reads it and
prints an audit; it does not modify or export the dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
RANDOM_STATE = 42
TEST_SIZE = 0.20


def audit_dataset(csv_path: Path) -> None:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place creditcard.csv in the repository root or data/ folder, "
            "or pass its path with --data."
        )

    data = pd.read_csv(csv_path)

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    unexpected_columns = [column for column in data.columns if column not in EXPECTED_COLUMNS]
    if missing_columns or unexpected_columns:
        raise ValueError(
            "Unexpected dataset schema. "
            f"Missing columns: {missing_columns}; unexpected columns: {unexpected_columns}"
        )

    if data["Class"].isna().any():
        raise ValueError("Target column 'Class' contains missing values.")

    target_values = set(data["Class"].unique())
    if not target_values.issubset({0, 1}) or target_values != {0, 1}:
        raise ValueError(f"Expected binary Class values 0 and 1; found {sorted(target_values)}.")

    missing_values = int(data.isna().sum().sum())
    duplicate_rows = int(data.duplicated().sum())
    cleaned = data.drop_duplicates().copy()

    print("DATASET AUDIT")
    print(f"Source: {csv_path}")
    print(f"Original rows: {len(data):,}")
    print(f"Columns: {len(data.columns)}")
    print(f"Missing values: {missing_values:,}")
    print(f"Exact duplicate rows: {duplicate_rows:,}")
    print(f"Rows after removing exact duplicates: {len(cleaned):,}")
    print("\nCLASS DISTRIBUTION (after deduplication)")
    counts = cleaned["Class"].value_counts().sort_index()
    for label, count in counts.items():
        name = "Legitimate" if label == 0 else "Fraud"
        print(f"Class {label} ({name}): {count:,} ({count / len(cleaned):.4%})")

    X = cleaned.drop(columns="Class")
    y = cleaned["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("\nSTRATIFIED TRAIN/TEST SPLIT")
    print(f"Random state: {RANDOM_STATE}")
    print(f"Training rows: {len(X_train):,} | legitimate: {(y_train == 0).sum():,} | fraud: {(y_train == 1).sum():,}")
    print(f"Testing rows:  {len(X_test):,} | legitimate: {(y_test == 0).sum():,} | fraud: {(y_test == 1).sum():,}")
    print("\nNo scaling, feature selection, or resampling is performed by this audit script.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("creditcard.csv"),
        help="Path to the source CSV (default: ./creditcard.csv).",
    )
    args = parser.parse_args()
    audit_dataset(args.data)


if __name__ == "__main__":
    main()
