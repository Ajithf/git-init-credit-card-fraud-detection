"""Scale features and select informative variables using training data only.

This is a training-only feature selection experiment. The test partition is
transformed with already-fitted objects and is never used to fit the scaler or
selector. No resampling is performed here.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from preprocess_dataset import prepare_dataset


@dataclass
class FeatureSelectionResult:
    X_train_selected: pd.DataFrame
    X_test_selected: pd.DataFrame
    selected_features: list[str]
    scaler: StandardScaler
    selector: SelectFromModel


def engineer_and_select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    *,
    random_state: int = 42,
) -> FeatureSelectionResult:
    """Fit scaling and L1-based feature selection on training rows only."""
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and testing feature columns must match in the same order.")
    if X_train.empty or X_test.empty:
        raise ValueError("Training and testing feature matrices must not be empty.")
    if y_train.nunique() != 2:
        raise ValueError("Training target must contain both classes.")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)

    selector_model = LogisticRegression(
        penalty="l1",
        solver="liblinear",
        class_weight="balanced",
        C=0.1,
        max_iter=3000,
        random_state=random_state,
    )
    selector = SelectFromModel(selector_model, threshold="median")
    train_selected = selector.fit_transform(train_scaled, y_train)
    test_selected = selector.transform(test_scaled)

    selected_features = X_train.columns[selector.get_support()].tolist()
    if not selected_features:
        raise RuntimeError("Feature selection removed every feature.")

    return FeatureSelectionResult(
        X_train_selected=pd.DataFrame(
            train_selected, columns=selected_features, index=X_train.index
        ),
        X_test_selected=pd.DataFrame(
            test_selected, columns=selected_features, index=X_test.index
        ),
        selected_features=selected_features,
        scaler=scaler,
        selector=selector,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    split = prepare_dataset(args.data, random_state=args.random_state)
    result = engineer_and_select_features(
        split.X_train, split.y_train, split.X_test, random_state=args.random_state
    )

    print("FEATURE ENGINEERING AND SELECTION")
    print(f"Original feature count: {split.X_train.shape[1]}")
    print(f"Selected feature count: {len(result.selected_features)}")
    print(f"Selected features: {', '.join(result.selected_features)}")
    print(f"Training matrix shape: {result.X_train_selected.shape}")
    print(f"Testing matrix shape: {result.X_test_selected.shape}")
    print("Scaler fit rows: training partition only.")
    print("Feature selector fit rows: training partition only.")
    print("Test partition used only for transform; no resampling performed.")


if __name__ == "__main__":
    main()
