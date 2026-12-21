"""Execute the maintained fraud notebook locally and save only aggregate evidence.

A sequential Python runner avoids the need for a running Jupyter server or
kernel sockets. The repository notebook is the executable source of truth.
Place the authorised CSV at data/creditcard.csv (or beside the notebook).
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import imblearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy
import pandas
import scipy
import seaborn
import sklearn
import sklearn_compat


def run_notebook(output_dir: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(root / "Credit_Card_Fraud_Detection_Professional.ipynb", as_version=4)
    env = {"__name__": "__main__"}
    count = 0
    total = sum(cell.cell_type == "code" for cell in notebook.cells)
    previous = Path.cwd()
    os.chdir(root)
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            count += 1
            cell_started = perf_counter()
            print(f"Executing notebook code cell {count}/{total}", flush=True)
            outputs = []

            def display(obj):
                value = obj.to_string() if isinstance(obj, pandas.DataFrame) else str(obj)
                outputs.append(nbformat.v4.new_output("display_data", data={"text/plain": value}))

            def show(*args, **kwargs):
                for j, number in enumerate(plt.get_fignums()):
                    fig = plt.figure(number)
                    buffer = io.BytesIO()
                    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
                    raw = buffer.getvalue()
                    (output_dir / f"cell_{index}_plot_{j}_{len(outputs)}.png").write_bytes(raw)
                    outputs.append(nbformat.v4.new_output("display_data", data={
                        "image/png": base64.b64encode(raw).decode(),
                        "text/plain": "<Matplotlib figure>",
                    }))
                plt.close("all")

            env["display"] = display
            plt.show = show
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                exec(compile(cell.source, f"notebook_cell_{index}", "exec"), env)
            if stream.getvalue():
                outputs.insert(0, nbformat.v4.new_output("stream", name="stdout", text=stream.getvalue()))
                print(stream.getvalue(), flush=True)
            for output in outputs:
                if output.output_type == "display_data" and "image/png" not in output.data:
                    print(output.data["text/plain"], flush=True)
            cell.outputs = outputs
            cell.execution_count = count
            print(f"Cell {count}/{total} completed in {perf_counter() - cell_started:.2f}s", flush=True)

        notebook.metadata["execution_method"] = "Sequential execution of notebook source cells in Python"
        nbformat.validate(notebook)
        nbformat.write(notebook, output_dir / "executed_notebook.ipynb")
        env["results_df"].to_csv(output_dir / "notebook_metrics.csv")
        with env["DATA_PATH"].open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        metadata = {
            "dataset_sha256": digest, "rows": len(env["df"]), "clean_rows": len(env["df_model"]),
            "train_rows": len(env["X_train"]), "test_rows": len(env["X_test"]),
            "test_fraud": int(env["y_test"].sum()), "seed": env["RANDOM_STATE"], "test_size": env["TEST_SIZE"],
            "python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__, "imbalanced_learn": imblearn.__version__,
            "sklearn_compat": sklearn_compat.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "seaborn": seaborn.__version__,
            "execution_method": notebook.metadata["execution_method"],
        }
        (output_dir / "notebook_run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"All {total} code cells completed; evidence saved at {output_dir}", flush=True)
    finally:
        os.chdir(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/notebook_reproduction"))
    args = parser.parse_args()
    run_notebook(args.output_dir)


if __name__ == "__main__":
    main()
