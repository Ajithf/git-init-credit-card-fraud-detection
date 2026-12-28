# Credit Card Fraud Detection — Reproduction Guide

**Project owner:** Ajith Francis Santhiyagu  
**Last updated:** 21 December 2026

The professional notebook was successfully executed on the original checksum-verified dataset, and saved aggregate outputs. Both original models matched the earlier evaluation; a separate class-weighted Logistic Regression alternative also ran. See [real-data evidence](results/NOTEBOOK_REPRODUCTION.md). The source CSV remains private.

For the simplest reviewer commands, setup, troubleshooting and observed execution times, see the [run guide](RUN_GUIDE.md).

## 1. Required dataset

Place the authorised `creditcard.csv` file at one of these paths:
- `creditcard.csv` beside the notebook; or
- `data/creditcard.csv`.

Expected columns: `Time`, `V1` through `V28`, `Amount`, and binary target `Class` (0 = legitimate, 1 = fraud). The historical report describes 284,807 rows and 31 columns, but verify the supplied file rather than assuming it is identical.

Obtain the CSV from [Worldline / ULB on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Its file SHA-256 must match the digest recorded in [the run evidence](results/NOTEBOOK_REPRODUCTION.md) for an exact reproduction. Keep data local and comply with its source licensing.

## 2. Verified script path

```bash
python -m pip install -r requirements-core.txt
python scripts/train_models.py --data data/creditcard.csv
python -m unittest discover -s tests -v
```

Python 3.12 and the pinned core model dependencies are recommended. To generate optional EDA figures, install `requirements-baselines.txt` in a separate environment and consult [security status](SECURITY.md). Outputs go to `outputs/baselines/`; compare them against [results](results/README.md). The notebook-specific SMOTE workflow is described separately below.

## 3. Notebook environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements-notebook.txt
```

Open `Credit_Card_Fraud_Detection_Professional.ipynb` in an existing Jupyter or Google Colab environment and run from top to bottom, or execute all code cells headlessly with `python scripts/run_professional_notebook.py`. The runner saves verified aggregate notebook outputs without requiring Jupyter kernel sockets.

## 4. Required evidence to save

The notebook should produce and retain:
- Original and cleaned row counts, missing-value count, duplicate count and class distribution.
- Train and test partition sizes and fraud count in the untouched test set.
- For both models: accuracy, precision, recall, F1, average precision, ROC-AUC and confusion matrix.
- Precision-recall curve and classification report.
- Python and dependency versions, dataset source/licence, random seed and run date.

Compare the reproduced results against `results/notebook_metrics.csv` and the historical `model_evaluation_results.csv`. If they differ, investigate the dataset version, duplicate handling, split seed, package versions and model parameters. Do not adjust the new results to force a match.

## 5. Leakage warning

Do not use the older `Credit_card.ipynb` results as unbiased holdout performance. That notebook scales the full feature matrix before splitting and applies SMOTE before the later split. Use the professional notebook, where the split occurs first and SMOTE is confined to the Logistic Regression training pipeline.

## 6. What a successful rerun proves

A clean run on the authorised source CSV supports reproducibility of this educational baseline on that dataset and split. It does not prove production readiness. Further work would include temporal validation, cross-validation, threshold selection on validation data, calibration, cost-based evaluation and monitoring.
