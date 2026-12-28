# Run guide — Credit Card Fraud Detection

**Portfolio maintainer:** Ajith Francis Santhiyagu · **Python 3.12** · **Updated:** 28 December 2026

## Choose what you want to run

| Mode | Requires installation? | Requires original data? | Output |
|---|---|---|---|
| View saved results | Python only | No | Previously reproduced real-data metrics |
| Quick demo | Core dependencies | No | Freshly computed synthetic-data metrics for two models |
| Full reproduction | Notebook dependencies | Yes | Fresh SMOTE + Random Forest evaluation, plots and executed notebook |

Review the [already executed notebook](Credit_Card_Fraud_Detection_Professional.ipynb) and [aggregate evidence](results/NOTEBOOK_REPRODUCTION.md) directly on GitHub without downloading anything. To run locally, follow the commands below.

## 1. Clone and set up

Install Git and Python 3.12, then open a terminal.

```bash
git clone https://github.com/Ajithf/git-init-credit-card-fraud-detection.git
cd git-init-credit-card-fraud-detection
```

With Python 3.12 available as `python`, run `python --version` to confirm. On macOS/Linux, if `python` is not defined, use `python3.12` for initial setup; on Windows, use `py -3.12`.

```bash
python -m venv .venv
```

Activate the environment (choose the command for your OS):

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Windows Command Prompt: `.venv\Scripts\activate.bat`
- macOS/Linux: `source .venv/bin/activate`

If PowerShell blocks activation, use Command Prompt or run commands with `.venv\Scripts\python.exe` directly. No security-policy changes are required.

## 2. Immediate output (no dataset or packages)

```bash
python scripts/run_project.py results
```

Expected terminal output includes:

```text
SAVED REAL-DATA RESULTS (21 December 2026; no new training)
Logistic Regression + SMOTE: accuracy=97.37%, precision=5.30%, recall=87.37%, F1=10.00%, AP=0.6750
Random Forest (class-weighted): accuracy=99.95%, precision=95.83%, recall=72.63%, F1=82.63%, AP=0.8106
Completed results in ...s.
```

## 3. Quick runnable demo and automated tests (no dataset)

```bash
python -m pip install -r requirements-core.txt
python scripts/run_project.py demo
python -m unittest discover -s tests -v
```

The demo generates 240 synthetic transactions and fits the supplementary class-weighted Logistic Regression and Random Forest pipelines. It prints evaluation metrics, writes `outputs/reviewer_demo/metrics.csv` and `runtime.json`, and does not need Jupyter, Kaggle, Matplotlib or Pillow. The core environment is audited independently. These artificial results are **not** real fraud-detection performance. The tests check schema, duplicate handling, split, feature selection and evaluation.

## 4. Full real-data reproduction

The full notebook requires the optional visualization stack. Review the [extended dependency advisory](SECURITY.md) before installing; do not process untrusted images. For the separate class-weighted baseline (without plots or Pillow), use `requirements-core.txt` and `python scripts/train_models.py --data data/creditcard.csv` after obtaining the authorised dataset.

1. Read the [Worldline/ULB dataset terms](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and download the original CSV (approximately 151 MB extracted). You may need to sign in to Kaggle.
2. Extract and place it at `data/creditcard.csv` under the repository root. Do not commit the CSV.
3. Run:

```bash
python -m pip install -r requirements-notebook.txt
python scripts/run_project.py full
```

The runner checks the original file's SHA-256, runs all five maintained notebook cells in sequence, reports elapsed time for every cell, and writes aggregate outputs to `outputs/notebook_reproduction/`:
- `executed_notebook.ipynb`
- `notebook_metrics.csv`
- `notebook_run_metadata.json` and `runtime.json`
- Class distribution, confusion matrices and precision-recall curve PNGs.

Expected output: 284,807 original transactions, 283,726 after duplicate removal, 56,746 test rows, and the metrics listed in step 2. Compare the full saved evidence before drawing conclusions. The older exploratory notebook is archived and is not the recommended workflow.

## 5. Run time and hardware

See [measured runtime](results/RUNTIME.md) for a dated benchmark and scope. Setup and downloading may take additional minutes depending on network speed. Runtime depends on CPU, RAM, operating system and library versions; a reviewer should not expect identical timing on their computer. Allow extra time on a laptop. Use a 64-bit Python environment and preferably 8 GB RAM or more for the full notebook.

## 6. Troubleshooting

| Symptom | Action |
|---|---|
| Python not recognised | Install Python 3.12; confirm the virtual environment and interpreter. |
| Missing module | Install the correct requirements file in the same virtual environment. |
| Dataset missing | Place the authorised extracted CSV at `data/creditcard.csv`. |
| Fingerprint mismatch | Verify you downloaded the exact source version; avoid replacing data blindly. |
| Long training | Wait for the next cell completion message. Cell 4 fits both models and usually takes the longest. |
| Run interrupted / failed | Inspect the terminal error, resolve it, and rerun; a failed run is not a successful result. |
| Out of memory | Close other programs, use more RAM, or run the synthetic demonstration. |
| Metrics differ | Check the source hash, pinned dependencies, split and parameters; report real differences honestly. |

Only educational baseline validation is claimed. No live fraud prediction service, production readiness or guarantee against all machine-specific errors is implied. The reviewer helper and guidance are AI-assisted maintenance.
