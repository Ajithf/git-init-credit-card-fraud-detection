# Credit Card Fraud Detection — Reproduction Guide

**Project owner:** Ajith Francis Santhiyagu  
**Last updated:** 20 December 2026

The professional notebook is designed to split before resampling. Its code has not yet been executed in the repository because the source CSV is not committed or attached to this conversation.

## 1. Required dataset

Place the authorised `creditcard.csv` file at one of these paths:
- `creditcard.csv` beside the notebook; or
- `data/creditcard.csv`.

Expected columns: `Time`, `V1` through `V28`, `Amount`, and binary target `Class` (0 = legitimate, 1 = fraud). The historical report describes 284,807 rows and 31 columns, but verify the supplied file rather than assuming it is identical.

Do not commit the CSV unless its licence permits public redistribution.

## 2. Environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open `Credit_Card_Fraud_Detection_Professional.ipynb` in Jupyter or Google Colab and run it from top to bottom.

## 3. Required evidence to save

The notebook should produce and retain:
- Original and cleaned row counts, missing-value count, duplicate count and class distribution.
- Train and test partition sizes and fraud count in the untouched test set.
- For both models: accuracy, precision, recall, F1, average precision, ROC-AUC and confusion matrix.
- Precision-recall curve and classification report.
- Python and dependency versions, dataset source/licence, random seed and run date.

Compare the reproduced results against `model_evaluation_results.csv`. If they differ, investigate the dataset version, duplicate handling, split seed, package versions and model parameters. Do not adjust the new results to force a match.

## 4. Leakage warning

Do not use the older `Credit_card.ipynb` results as unbiased holdout performance. That notebook scales the full feature matrix before splitting and applies SMOTE before the later split. Use the professional notebook, where the split occurs first and SMOTE is confined to the Logistic Regression training pipeline.

## 5. What a successful rerun proves

A clean run on the authorised source CSV supports reproducibility of this educational baseline on that dataset and split. It does not prove production readiness. Further work would include temporal validation, cross-validation, threshold selection on validation data, calibration, cost-based evaluation and monitoring.
