# Credit Card Fraud Detection
### Machine Learning • Imbalanced Classification • Model Evaluation

![Quality checks](https://github.com/Ajithf/git-init-credit-card-fraud-detection/actions/workflows/quality-checks.yml/badge.svg)
![Core dependency audit](https://github.com/Ajithf/git-init-credit-card-fraud-detection/actions/workflows/core-dependency-audit.yml/badge.svg?branch=main)
![Extended dependency audit](https://github.com/Ajithf/git-init-credit-card-fraud-detection/actions/workflows/dependency-audit.yml/badge.svg?branch=main)
[![Live project](https://img.shields.io/badge/Project-Website-2563eb)](https://git-init-credit-card-fraud-detection-ajithfs-projects.vercel.app/)

A reproducible machine-learning study of credit-card transaction fraud detection, with an emphasis on class imbalance, leakage-aware preprocessing and practical model evaluation.

**Portfolio maintainer:** Ajith Francis Santhiyagu

- **Portfolio:** https://ajithfrancissanthiyagu.netlify.app/
- **GitHub:** https://github.com/Ajithf

## Start here — run the project

From a cloned repository with Python 3.12:

```bash
python scripts/run_project.py results
```

This prints the committed, verified real-data metrics immediately (no dataset or packages). For freshly computed output without the original CSV:

```bash
python -m pip install -r requirements-core.txt
python scripts/run_project.py demo
```

For full reproduction, installation, dataset setup, output files and elapsed-time reporting, follow the **[step-by-step run guide](RUN_GUIDE.md)** and **[measured runtime](results/RUNTIME.md)**. The demo uses synthetic data; it is not a real-data benchmark. The core requirements deliberately exclude plotting and Jupyter dependencies. For optional exploratory plots, install `requirements-baselines.txt`; the full notebook uses `requirements-notebook.txt`.

## Project resources

- [Live project website](https://git-init-credit-card-fraud-detection-ajithfs-projects.vercel.app/)
- [Architecture and evaluation workflow](ARCHITECTURE.md)
- [Professional methodology notebook (executed outputs)](Credit_Card_Fraud_Detection_Professional.ipynb)
- [Full model evaluation report](MODEL_EVALUATION_RESULTS.md)
- [Model evaluation results (CSV)](model_evaluation_results.csv)
- [Original exploratory notebook](Credit_card.ipynb)

## Dataset audit

The supplied dataset contains **284,807 rows and 31 columns** (Time, V1–V28, Amount, Class). It contains 492 fraud rows and 284,315 legitimate rows before cleaning, no missing values, and 1,081 exact duplicate rows. Exact duplicates were removed before the stratified split, leaving 283,726 rows: 473 fraud and 283,253 legitimate transactions.

The supplied CSV is byte-for-byte identical (SHA-256) to the [Worldline / ULB dataset published on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), which lists Open Database / Database Contents licensing. The CSV is intentionally not committed. Obtain it from the source under its terms and keep it local. See [dataset provenance](results/NOTEBOOK_REPRODUCTION.md).

## Verified baseline run — 21 December 2026

An AI-assisted maintenance run on the uploaded CSV evaluated two class-weighted models on the same stratified holdout (56,746 transactions, 95 fraud cases). The full aggregate evidence, exact versions and dataset fingerprint are in [results/README.md](results/README.md).

| Model | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (class-weighted) | 5.64% | 87.37% | 10.59% | 0.6719 | 0.9657 |
| Random Forest (class-weighted) | 95.83% | 72.63% | 82.63% | 0.8106 | 0.9338 |

Random Forest matches the historical rounded metrics and confusion matrix. The class-weighted Logistic Regression is a new alternative to SMOTE; the historical SMOTE result was also reproduced in the original professional notebook workflow below.

### Quick start (Python 3.12)

```bash
python -m pip install -r requirements-core.txt
python scripts/verify_dataset.py --data data/creditcard.csv
python scripts/train_models.py --data data/creditcard.csv
python -m unittest discover -s tests -v
```

Place an authorised CSV under `data/`. Source data and generated outputs are excluded from Git. With the optional plotting dependencies installed, the workflow also includes descriptive EDA (`scripts/explore_dataset.py`) and a separate train-only feature-selection experiment (`scripts/feature_engineering.py`), neither used to select the fixed baseline models.

## Original notebook baseline results — reproduced on 21 December 2026

Both original baseline models were freshly executed on the checksum-verified source CSV. All five code cells completed, and every rounded historical metric and confusion matrix count matched. The [executed notebook](Credit_Card_Fraud_Detection_Professional.ipynb), [exact metrics](results/notebook_metrics.csv), and [run evidence](results/NOTEBOOK_REPRODUCTION.md) contain the outputs.

| Model | Accuracy | Precision | Recall | F1-score | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + SMOTE | 97.37% | 5.30% | 87.37% | 10.00% | 0.6750 | 0.9626 |
| Random Forest (class-weighted) | 99.95% | 95.83% | 72.63% | 82.63% | 0.8106 | 0.9338 |

**Confusion matrix counts (TN / FP / FN / TP):**
- Logistic Regression + SMOTE: 55,169 / 1,482 / 12 / 83.
- Random Forest (class-weighted): 56,648 / 3 / 26 / 69.

**Interpretation:** Logistic Regression identified more fraud cases (higher recall) but generated many more false positives. The class-weighted Random Forest had higher precision and average precision on this split, but missed more fraud cases. The right operating point depends on the cost of missed fraud and the capacity to review alerts.

Both original results were reproduced; the separate class-weighted baseline script also corroborates Random Forest. The separate legacy exploratory notebook contains an experiment that fits scaling to the full dataset and applies SMOTE before a subsequent train/test split; those outputs are affected by data leakage and must not be used as unbiased evaluation evidence. The professional notebook's code uses the correct split-before-SMOTE design, and has now been executed successfully. See [MODEL_EVALUATION_RESULTS.md](MODEL_EVALUATION_RESULTS.md) and [PROJECT_AUDIT.md](PROJECT_AUDIT.md) for the evidence review.

## Methodology

- Exact duplicate rows are removed before splitting to reduce identical-record overlap between train and test partitions.
- A stratified 80/20 train/test split is used.
- SMOTE is applied only inside the Logistic Regression training pipeline.
- The Random Forest uses class_weight=balanced_subsample on the original imbalanced training data; it does not use SMOTE.
- The held-out test set retains the natural class distribution; it has been examined in historical work, so it is not a prospectively independent test.
- Metrics include precision, recall, F1-score, average precision, ROC-AUC and confusion-matrix counts.

## Reproducibility checklist

Follow [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md) for the dataset schema, clean-environment setup, expected outputs and metric comparison steps.

## Run the professional notebook

1. Open the professional notebook in Google Colab or Jupyter.
2. Place creditcard.csv beside the notebook, in data/creditcard.csv, or at /content/creditcard.csv in Colab.
3. Install dependencies using `python -m pip install -r requirements-notebook.txt`.
4. Run the cells from top to bottom. Save the outputs and compare your reproduced results with the historical figures in this report. Differences may occur with changed data or library versions. The committed professional notebook contains actual aggregate outputs; raw rows are intentionally omitted.

### Run directly without opening Jupyter

```bash
python -m pip install -r requirements-notebook.txt
python scripts/run_professional_notebook.py
```

This executes the maintained notebook source sequentially and saves the executed notebook, exact metric CSV, figures and run metadata under `outputs/notebook_reproduction/`.

## Exploratory notebook warning

The older `Credit_card.ipynb` is retained as exploratory history. Its code scales the full feature matrix before splitting and applies SMOTE to the full dataset before a later train/test split. This exposes the evaluation data to preprocessing/resampling and makes those experiments unsuitable as unbiased holdout results. Use the professional notebook for the documented split-before-resampling methodology.

## Licensing and maintenance

See [licensing and dataset provenance](LICENSING.md) and [dependency security status](SECURITY.md). Core (model-only) and extended (plotting/notebook) dependency audits are displayed separately; neither certifies production readiness. The extended environment retains the documented unresolved Pillow advisory.

## Responsible use and limitations

This is an educational analytical project, not a production fraud-prevention system. The evaluation uses one random stratified split, not temporal validation. Further work should include cross-validation, threshold selection on validation data, calibration, cost-sensitive evaluation, robustness checks, monitoring and model governance. Predictions should not be used as the sole basis for financial decisions.

---
**Ajith Francis Santhiyagu**
