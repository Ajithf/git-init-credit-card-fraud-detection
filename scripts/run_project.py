"""Reviewer entry point: saved results, synthetic demo, or verified full notebook."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def show_results() -> None:
    print("SAVED REAL-DATA RESULTS (21 December 2026; no new training)")
    with (ROOT / "results/notebook_metrics.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            print(f"{row['Model']}: accuracy={float(row['Accuracy']):.2%}, "
                  f"precision={float(row['Precision']):.2%}, recall={float(row['Recall']):.2%}, "
                  f"F1={float(row['F1-score']):.2%}, AP={float(row['Average precision']):.4f}")
    print("Source: results/NOTEBOOK_REPRODUCTION.md")


def demo(output: Path) -> None:
    import numpy as np
    import pandas as pd
    from preprocess_dataset import EXPECTED_COLUMNS
    from train_models import evaluate_baselines

    print("SYNTHETIC DEMO ONLY — not a real fraud benchmark.", flush=True)
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(240, 30)), columns=EXPECTED_COLUMNS[:-1])
    frame["Class"] = np.repeat([0, 1], [192, 48])
    frame.loc[frame["Class"] == 1, "V1"] += 3
    with tempfile.TemporaryDirectory() as temporary:
        data = Path(temporary) / "synthetic.csv"
        frame.to_csv(data, index=False)
        evaluate_baselines(data, output, trees=10, jobs=1)
    print(f"Synthetic metrics saved to {output}")


def full(output: Path) -> None:
    # Match the notebook's candidate path order; refuse any different CSV.
    data = next((p for p in (Path("/content/creditcard.csv"), ROOT / "creditcard.csv",
                             ROOT / "data/creditcard.csv") if p.is_file()), None)
    if data is None:
        raise FileNotFoundError("Download the authorised creditcard.csv from "
                                "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
                                "and place it in data/creditcard.csv. See RUN_GUIDE.md.")
    print("Verifying original dataset SHA-256...", flush=True)
    with data.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != EXPECTED_SHA:
        raise ValueError("Dataset fingerprint differs from the verified original. "
                         "Check the selected CSV and do not overwrite your data.")
    print("Verified source. Running all five professional notebook cells...", flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts/run_professional_notebook.py"),
                    "--output-dir", str(output)], cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("results", "demo", "full"), default="results")
    args = parser.parse_args()
    started = perf_counter()
    try:
        if args.mode == "results":
            show_results()
        else:
            output = ROOT / "outputs" / ("reviewer_demo" if args.mode == "demo" else "notebook_reproduction")
            if args.mode == "demo":
                demo(output)
            else:
                full(output)
            elapsed = perf_counter() - started
            (output / "runtime.json").write_text(json.dumps({
                "mode": args.mode, "elapsed_seconds": round(elapsed, 3),
                "python": platform.python_version(), "platform": platform.platform(),
                "visible_logical_cpus": os.cpu_count(),
                "scope": "Execution only; excludes installation and dataset download.",
            }, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"Run failed after {perf_counter() - started:.2f}s: {exc}", file=sys.stderr)
        print("See RUN_GUIDE.md for installation and troubleshooting.", file=sys.stderr)
        return 1
    print(f"Completed {args.mode} in {perf_counter() - started:.2f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
