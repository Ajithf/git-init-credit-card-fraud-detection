# Reviewer execution benchmark — 21 December 2026

Measured on a Linux x86-64 CPU environment (AMD EPYC 9V74 processor, 9 visible logical CPUs, approximately 9.7 GiB of visible RAM), Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and imbalanced-learn 0.14.1. BLAS/OpenMP thread settings were capped at 2 for the benchmark; Random Forest retained its notebook settings. The timing is one observed wall-clock run, not a guaranteed minimum or performance SLA. It includes execution and report writing but excludes cloning, installing packages, dataset downloading and Python interpreter startup before the script timer.

| Command | Data | Observed execution |
|---|---|---:|
| `python scripts/run_project.py results` | Saved aggregates only | Under 1 second |
| `python scripts/run_project.py demo` | 240 synthetic rows | 2.94 seconds |
| `python scripts/run_project.py full` | 284,807 original rows | 38.63 seconds |

The full run confirmed the exact byte-for-byte matching metrics CSV from the maintained notebook. It generated an executed notebook, plots, and runtime metadata without publishing raw transactions.

### Full execution stages

| Notebook step | Observed time |
|---|---:|
| 1. Dependency imports and source data load | 6.36 s |
| 2. Duplicate removal and class distribution | 1.78 s |
| 3. Stratified split | 0.31 s |
| 4. Fit and evaluate both models | 23.76 s |
| 5. Classification reports and plots | 1.39 s |

The total also includes SHA-256 verification, runner imports, notebook serialisation and other overhead. Actual run time varies; install the dependencies and obtain the authorised CSV first. The runner records the elapsed time on the reviewer's computer in the ignored local `outputs/notebook_reproduction/runtime.json` (or `outputs/reviewer_demo/runtime.json` for the synthetic demo).

See [run instructions](../RUN_GUIDE.md), [exact metrics](notebook_metrics.csv), and [original notebook reproduction evidence](NOTEBOOK_REPRODUCTION.md).
