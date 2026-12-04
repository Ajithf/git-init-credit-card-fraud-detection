# Credit Card Fraud Detection

A Python-based exploratory machine-learning project focused on analysing anonymised credit-card transaction data and supporting fraud-detection workflows.

## Project overview

Credit-card fraud detection is a highly imbalanced classification problem: fraudulent transactions are rare compared with legitimate transactions. This project provides a notebook-based environment for exploring transaction data and developing an analytical approach to identifying potentially fraudulent activity.

## Dataset

The notebook currently loads a CSV file named `creditcard.csv` from `/content/creditcard.csv`.

The dataset preview in the notebook shows:

- **284,807 transactions**
- **31 columns**
- Features named `Time`, `V1`–`V28`, `Amount`, and `Class`

The dataset file is not currently included in this repository. Place the dataset at the path expected by the notebook, or update the loading cell to match your own file location. Only use a dataset you are authorised to access.

## Repository contents

| File | Description |
| --- | --- |
| `Credit_card.ipynb` | Main Jupyter notebook for the project |

## Getting started

1. Clone or download this repository.
2. Open `Credit_card.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
3. Obtain the dataset separately and make it available at `/content/creditcard.csv` (or update the notebook's CSV path).
4. Run the notebook cells in order.

## Current scope

The notebook includes initial data loading, inspection of the dataset columns and dimensions, and a data-preprocessing section. Further modelling steps, evaluation metrics, and results should be documented here once they have been verified in the completed notebook.

## Responsible use

This is an educational and analytical project, not a production fraud-prevention system. Model outputs should not be used as the sole basis for financial decisions. Any future evaluation should account for class imbalance and report appropriate fraud-detection metrics.

## Author

**Ajith Francis Santhiyagu**

- Portfolio: https://ajithfrancissanthiyagu.netlify.app/
- GitHub: https://github.com/Ajithf
