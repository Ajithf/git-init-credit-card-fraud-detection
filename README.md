# Credit Card Fraud Detection
### Machine Learning • Imbalanced Classification • Model Evaluation

![Quality checks](https://github.com/Ajithf/git-init-credit-card-fraud-detection/actions/workflows/quality-checks.yml/badge.svg)
[![Live project](https://img.shields.io/badge/Project-Website-2563eb)](https://git-init-credit-card-fraud-detection-ajithfs-projects.vercel.app/)

A reproducible machine-learning study of credit-card transaction fraud detection, with an emphasis on class imbalance, leakage-aware preprocessing and practical model evaluation.

**Author:** Ajith Francis Santhiyagu

- **Portfolio:** https://ajithfrancissanthiyagu.netlify.app/
- **GitHub:** https://github.com/Ajithf

## Project resources

- [Live project website](https://git-init-credit-card-fraud-detection-ajithfs-projects.vercel.app/)
- [Architecture and evaluation workflow](ARCHITECTURE.md)
- [Professional notebook with measured results](Credit_Card_Fraud_Detection_Professional.ipynb)
- [Full model evaluation report](MODEL_EVALUATION_RESULTS.md)
- [Model evaluation results (CSV)](model_evaluation_results.csv)
- [Original exploratory notebook](Credit_card.ipynb)

## Dataset audit

The supplied dataset contains **284,807 rows and 31 columns** (Time, V1–V28, Amount, Class). It contains 492 fraud rows and 284,315 legitimate rows before cleaning, no missing values, and 1,081 exact duplicate rows. Exact duplicates were removed before the stratified split, leaving 283,726 rows: 473 fraud and 283,253 legitimate transactions.

The CSV is intentionally not committed to this public repository. Use a dataset copy you are authorised to access and keep it local.

## Measured holdout results

The models were evaluated on the same stratified 80/20 holdout split after duplicate removal (random state 42). The test set contained 56,746 transactions, including 95 fraud cases.

| Model | Accuracy | Precision | Recall | F1-score | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + SMOTE | 97.37% | 5.30% | 87.37% | 10.00% | 0.6750 | 0.9626 |
| Random Forest (class-weighted) | 99.95% | 95.83% | 72.63% | 82.63% | 0.8106 | 0.9338 |

**Confusion matrix counts (TN / FP / FN / TP):**
- Logistic Regression + SMOTE: 55,169 / 1,482 / 12 / 83.
- Random Forest (class-weighted): 56,648 / 3 / 26 / 69.

**Interpretation:** Logistic Regression identified more fraud cases (higher recall) but generated many more false positives. The class-weighted Random Forest had higher precision and average precision on this split, but missed more fraud cases. The right operating point depends on the cost of missed fraud and the capacity to review alerts.

These are measured baseline results from one holdout split, not production validation or a guarantee of future performance. See [MODEL_EVALUATION_RESULTS.md](MODEL_EVALUATION_RESULTS.md) for the full audit, methodology and limitations.

## Methodology

- Exact duplicate rows are removed before splitting to reduce identical-record overlap between train and test partitions.
- A stratified 80/20 train/test split is used.
- SMOTE is applied only inside the Logistic Regression training pipeline.
- The Random Forest uses class_weight=balanced_subsample on the original imbalanced training data; it does not use SMOTE.
- The untouched test set retains the natural class distribution.
- Metrics include precision, recall, F1-score, average precision, ROC-AUC and confusion-matrix counts.

## Run the professional notebook

1. Open the professional notebook in Google Colab or Jupyter.
2. Place creditcard.csv beside the notebook, in data/creditcard.csv, or at /content/creditcard.csv in Colab.
3. Install dependencies using pip install -r requirements.txt.
4. Run the cells from top to bottom and compare your results with the report. Differences may occur with changed data or library versions.

## Responsible use and limitations

This is an educational analytical project, not a production fraud-prevention system. The evaluation uses one random stratified split, not temporal validation. Further work should include cross-validation, threshold selection on validation data, calibration, cost-sensitive evaluation, robustness checks, monitoring and model governance. Predictions should not be used as the sole basis for financial decisions.

---
**Ajith Francis Santhiyagu**
