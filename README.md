# Credit Card Fraud Detection
### Machine Learning • Imbalanced Classification • Model Evaluation

![Quality checks](https://github.com/Ajithf/git-init-credit-card-fraud-detection/actions/workflows/quality-checks.yml/badge.svg)
[![Live project](https://img.shields.io/badge/Project-Website-2563eb)](https://git-init-credit-card-fraud-detection-ajithfs-projects.vercel.app/)

A notebook-based machine-learning project exploring credit-card transaction fraud detection, with a focus on class imbalance and responsible model evaluation.

**Author:** Ajith Francis Santhiyagu

- **Portfolio:** https://ajithfrancissanthiyagu.netlify.app/
- **GitHub:** https://github.com/Ajithf

## Project resources

- [Live project website](https://git-init-credit-card-fraud-detection-ajithfs-projects.vercel.app/)
- [Architecture and evaluation workflow](ARCHITECTURE.md)
- [Professional notebook](Credit_Card_Fraud_Detection_Professional.ipynb)
- [Original exploratory notebook](Credit_card.ipynb)

## Project overview

Fraud detection is an imbalanced binary-classification problem: legitimate transactions substantially outnumber fraudulent ones. Accuracy alone can therefore hide poor fraud detection. The professional notebook reports precision, recall, F1-score, average precision, ROC-AUC and confusion matrices.

## Dataset

The original notebook preview shows **284,807 rows and 31 columns**, including `Time`, `V1`–`V28`, `Amount` and `Class`. The CSV dataset is not stored in this repository.

The professional notebook searches for `creditcard.csv` in:
- `/content/creditcard.csv` (Google Colab)
- `creditcard.csv` (notebook working directory)
- `data/creditcard.csv`

Obtain the dataset separately from a source you are authorised to use. Do not commit sensitive or restricted data to the repository.

## Run the professional notebook

1. Open [Credit_Card_Fraud_Detection_Professional.ipynb](Credit_Card_Fraud_Detection_Professional.ipynb) in Google Colab or Jupyter.
2. Upload or place `creditcard.csv` in one of the supported locations.
3. Run the cells from top to bottom. The first setup cell installs `imbalanced-learn`.
4. Review the generated evaluation metrics and plots; results are produced at runtime and are not pre-claimed here.

For a local environment, install dependencies with:

```bash
pip install -r requirements.txt
```

## Methodology and evaluation notes

The professional workflow splits the original data into training and test sets before resampling. SMOTE is fitted only within the training pipeline; the test set retains its original class distribution. This avoids the data leakage present in the original notebook's resampling sequence.

Two baseline models are compared:
- Logistic Regression with feature scaling and SMOTE
- Random Forest with SMOTE

The models are educational baselines. Threshold selection, cross-validation, temporal validation, calibration, cost-sensitive evaluation and monitoring are potential future extensions.

## Responsible use and limitations

This project is for learning and analytical demonstration. It is not a production fraud-prevention system, and model predictions should not be used as the sole basis for financial decisions. Performance must be independently validated before any real-world use.

---
**Ajith Francis Santhiyagu**