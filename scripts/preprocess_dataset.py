"""Clean and split the credit-card fraud dataset without leakage.

Exact duplicate rows are removed before splitting. The test partition is kept
at its natural class distribution. This module deliberately does not scale,
select features, or resample; those transformations belong inside training
pipelines fitted only on training data.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
RANDOM_STATE = 42
TEST_SIZE = 0.20


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    original_rows: int
    duplicate_rows_removed: int


def load_and_clean(csv_path: Path) -> tuple[pd.DataFrame, int, int]:
    """Load, validate, and remove exact duplicate observations."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data = pd.read_csv(csv_path)
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in data.columns]
    unexpected_columns = [col for col in data.columns if col not in EXPECTED_COLUMNS]
    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Invalid dataset schema. Missing: {missing_columns}; "
            f"unexpected: {unexpected_columns}"
        )

    data = data.loc[:, EXPECTED_COLUMNS].copy()
    if data.isna().any().any():
        missing_counts = data.isna().sum()
        raise ValueError(
            "Missing values detected; define an explicit imputation strategy "
            f"before modelling. Counts: {missing_counts[missing_counts > 0].to_dict()}"
        )

    non_numeric = data.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise TypeError(f"All model columns must be numeric; non-numeric: {non_numeric}")

    if not set(data["Class"].unique()).issubset({0, 1}) or set(data["Class"].unique()) != {0, 1}:
        raise ValueError("Target 'Class' must contain both binary labels 0 and 1.")

    feature_values = data.drop(columns="Class").to_numpy()
    if not pd.notna(feature_values).all():
        raise ValueError("Feature matrix contains non-finite or missing values.")
    if not np.isfinite(feature_values).all():
        raise ValueError("Feature matrix contains infinite values.")

    original_rows = len(data)
    duplicate_rows = int(data.duplicated().sum())
    cleaned = data.drop_duplicates().copy()
    return cleaned, original_rows, duplicate_rows


def prepare_dataset(
    csv_path: Path,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Return a reproducible stratified split after duplicate removal."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1.")

    cleaned, original_rows, duplicate_rows = load_and_clean(csv_path)
    X = cleaned.drop(columns="Class")
    y = cleaned["Class"].astype("int64")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if set(X_train.index).intersection(X_test.index):
        raise RuntimeError("Train/test row overlap detected.")
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise RuntimeError("Stratification failed: both partitions must contain both classes.")

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        original_rows=original_rows,
        duplicate_rows_removed=duplicate_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    split = prepare_dataset(args.data, args.test_size, args.random_state)
    print("DATA CLEANING AND PREPROCESSING")
    print(f"Original rows: {split.original_rows:,}")
    print(f"Duplicates removed: {split.duplicate_rows_removed:,}")
    print(f"Clean rows: {len(split.X_train) + len(split.X_test):,}")
    print(f"Features: {split.X_train.shape[1]}")
    print(f"Training rows: {len(split.X_train):,}")
    print(f"  Legitimate: {(split.y_train == 0).sum():,}")
    print(f"  Fraud: {(split.y_train == 1).sum():,}")
    print(f"Testing rows: {len(split.X_test):,}")
    print(f"  Legitimate: {(split.y_test == 0).sum():,}")
    print(f"  Fraud: {(split.y_test == 1).sum():,}")
    print(f"Random state: {args.random_state}; test size: {args.test_size:.0%}")
    print("Leakage check: train and test row indices are disjoint.")
    print("No scaling or resampling has been applied.")


if __name__ == "__main__":
    main()
