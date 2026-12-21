"""Generate exploratory analysis for the credit-card fraud dataset.

The script removes exact duplicate rows for analysis, reports class imbalance,
and saves plots locally. This is descriptive full-dataset EDA, not a source of
model-selection decisions. Generated files are not intended for Git commits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


def explore_dataset(csv_path: Path, output_dir: Path) -> None:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data = pd.read_csv(csv_path)
    missing = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if data["Class"].isna().any() or set(data["Class"].unique()) != {0, 1}:
        raise ValueError("Class must contain both non-missing binary values 0 and 1.")
    if data[EXPECTED_COLUMNS].select_dtypes(exclude="number").shape[1]:
        raise TypeError("All expected dataset columns must be numeric.")
    if not np.isfinite(data[EXPECTED_COLUMNS].to_numpy()).all():
        raise ValueError("Dataset contains infinite or non-finite values.")

    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = data["Class"].value_counts().sort_index()
    fraud_rate = float(data["Class"].mean())

    print("EXPLORATORY DATA ANALYSIS")
    print(f"Rows before deduplication: {data.shape[0] + duplicate_count:,}")
    print(f"Exact duplicates removed: {duplicate_count:,}")
    print(f"Rows analysed: {len(data):,}")
    print(f"Features: {data.shape[1] - 1}")
    print(f"Missing values: {int(data.isna().sum().sum()):,}")
    print(f"Legitimate transactions: {counts.get(0, 0):,}")
    print(f"Fraudulent transactions: {counts.get(1, 0):,}")
    print(f"Fraud rate: {fraud_rate:.4%}")
    print("\nAMOUNT SUMMARY")
    print(data.groupby("Class")["Amount"].describe().to_string())
    print("\nTOP ABSOLUTE FEATURE CORRELATIONS WITH CLASS")
    correlations = data.corr(numeric_only=True)["Class"].drop("Class")
    print(correlations.reindex(correlations.abs().sort_values(ascending=False).index).head(10).to_string())

    # Class distribution (log scale makes the minority class visible).
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Legitimate (0)", "Fraud (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_yscale("log")
    ax.set_ylabel("Number of transactions (log scale)")
    ax.set_title("Transaction class distribution after deduplication")
    for bar, value in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(fig)

    # Amount distributions use shared bins and a shared 99th-percentile cap.
    fig, ax = plt.subplots(figsize=(8, 5))
    capped = data["Amount"].clip(upper=data["Amount"].quantile(0.99))
    bins = np.histogram_bin_edges(capped, bins=60)
    for label, name in ((0, "Legitimate"), (1, "Fraud")):
        ax.hist(capped.loc[data["Class"] == label], bins=bins, alpha=0.55, density=True, label=name)
    ax.set_xlabel("Transaction amount (shared 99th-percentile cap)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction amount distributions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "amount_distribution.png", dpi=160)
    plt.close(fig)

    # Time is elapsed seconds in the source dataset, not a clock time.
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.histogram_bin_edges(data["Time"], bins=60)
    for label, name in ((0, "Legitimate"), (1, "Fraud")):
        values = data.loc[data["Class"] == label, "Time"]
        ax.hist(values, bins=bins, alpha=0.55, density=True, label=name)
    ax.set_xlabel("Elapsed seconds from the dataset's reference point")
    ax.set_ylabel("Density")
    ax.set_title("Transaction time distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "time_distribution.png", dpi=160)
    plt.close(fig)

    print(f"\nCharts saved to: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("creditcard.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    args = parser.parse_args()
    explore_dataset(args.data, args.output_dir)


if __name__ == "__main__":
    main()
