# Credit Card Fraud Detection — Reproduction Guide

**Project owner:** Ajith Francis Santhiyagu  
**Last updated:** 21 December 2026

The professional notebook is designed to split before resampling and still has no saved outputs. A separate class-weighted baseline script was successfully run on the uploaded CSV. See [real-data evidence](results/README.md) for the confirmed Random Forest reproduction and new Logistic Regression variant. The source CSV remains private.

## 1. Required dataset

Place the authorised `creditcard.csv` file at one of these paths:
- `creditcard.csv` beside the notebook; or
- `data/creditcard.csv`.

Expected columns: `Time`, `V1` through `V28`, `Amount`, and binary target `Class` (0 = legitimate, 1 = fraud). The historical report describes 284,807 rows and 31 columns, but verify the supplied file rather than assuming it is identical.

Do not commit the CSV unless its licence permits public redistribution.

## 2. Verified script path

```bash
python -m pip install -r requirements-baselines.txt
python scripts/train_models.py --data data/creditcard.csv
python -m unittest discover -s tests -v
```

Python 3.12 and the pinned baseline dependencies are recommended. Outputs go to `outputs/baselines/`; compare them against [results](results/README.md). The notebook-specific SMOTE workflow is described separately below.

## 3. Notebook environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open `Credit_Card_Fraud_Detection_Professional.ipynb` in Jupyter or Google Colab and run it from top to bottom.

## 4. Required evidence to save

The notebook should produce and retain:
- Original and cleaned row counts, missing-value count, duplicate count and class distribution.
- Train and test partition sizes and fraud count in the untouched test set.
- For both models: accuracy, precision, recall, F1, average precision, ROC-AUC and confusion matrix.
- Precision-recall curve and classification report.
- Python and dependency versions, dataset source/licence, random seed and run date.

Compare the reproduced results against `model_evaluation_results.csv`. If they differ, investigate the dataset version, duplicate handling, split seed, package versions and model parameters. Do not adjust the new results to force a match.

## 5. Leakage warning

Do not use the older `Credit_card.ipynb` results as unbiased holdout performance. That notebook scales the full feature matrix before splitting and applies SMOTE before the later split. Use the professional notebook, where the split occurs first and SMOTE is confined to the Logistic Regression training pipeline.

## 6. What a successful rerun proves

A clean run on the authorised source CSV supports reproducibility of this educational baseline on that dataset and split. It does not prove production readiness. Further work would include temporal validation, cross-validation, threshold selection on validation data, calibration, cost-based evaluation and monitoring.
