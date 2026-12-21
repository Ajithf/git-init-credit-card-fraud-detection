"""Run reproducible class-weighted fraud baselines and export aggregate metrics.

This is a supplementary experiment, separate from the historical SMOTE notebook.
The CSV stays local; exports contain only aggregate statistics and provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preprocess_dataset import RANDOM_STATE, TEST_SIZE, prepare_dataset


def evaluate_baselines(csv_path: Path, output_dir: Path, *, trees: int = 60,
                       jobs: int = 2) -> pd.DataFrame:
    split = prepare_dataset(csv_path)
    models = {
        "Logistic Regression (class-weighted)": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced",
                                                max_iter=2000, random_state=RANDOM_STATE)
        ),
        "Random Forest (class-weighted)": RandomForestClassifier(
            n_estimators=trees, max_depth=16, min_samples_leaf=2,
            class_weight="balanced_subsample", max_samples=0.7,
            random_state=RANDOM_STATE, n_jobs=jobs,
        ),
    }
    rows = []
    for name, model in models.items():
        print(f"Training {name}", flush=True)
        model.fit(split.X_train, split.y_train)
        prediction = model.predict(split.X_test)
        probability = model.predict_proba(split.X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(split.y_test, prediction, labels=[0, 1]).ravel()
        rows.append({
            "model": name,
            "accuracy": accuracy_score(split.y_test, prediction),
            "precision": precision_score(split.y_test, prediction, zero_division=0),
            "recall": recall_score(split.y_test, prediction, zero_division=0),
            "f1": f1_score(split.y_test, prediction, zero_division=0),
            "average_precision": average_precision_score(split.y_test, probability),
            "roc_auc": roc_auc_score(split.y_test, probability),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        })
    results = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "metrics.csv", index=False)
    with csv_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = {
        "dataset_sha256": digest,
        "original_rows": split.original_rows,
        "duplicate_rows_removed": split.duplicate_rows_removed,
        "train_rows": len(split.X_train), "test_rows": len(split.X_test),
        "train_fraud": int(split.y_train.sum()), "test_fraud": int(split.y_test.sum()),
        "features": split.X_train.columns.tolist(),
        "random_state": RANDOM_STATE, "test_size": TEST_SIZE,
        "random_forest_trees": trees,
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "note": "Fixed baselines, default prediction thresholds, no tuning on the test set.",
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                  encoding="utf-8")
    print(results.to_string(index=False), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baselines"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    evaluate_baselines(args.data, args.output_dir, jobs=args.jobs)


if __name__ == "__main__":
    main()
