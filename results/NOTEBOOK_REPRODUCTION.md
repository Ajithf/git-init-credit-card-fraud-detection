# Original notebook — verified real-data reproduction
**Run date:** 21 December 2026 · AI-assisted portfolio maintenance

The five executable cells of the professional notebook were run sequentially in Python (Jupyter kernel sockets were not available in the validation environment). This is an actual execution of its source cells using the official imbalanced-learn SMOTE implementation, not simulated output. The notebook's raw-record preview was removed before execution to preserve transaction privacy. The numerical workflow and model parameters were unchanged. Saved aggregate outputs are included in the [notebook](../Credit_Card_Fraud_Detection_Professional.ipynb).

## Provenance

The uploaded CSV and the official [Worldline / ULB credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) were independently hashed. Both matched:

`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`

The publisher describes anonymised September 2013 transactions from European cardholders and lists Database: Open Database and Contents: Database Contents licensing. Credit: Worldline and the Machine Learning Group, Université Libre de Bruxelles. See Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015. The raw CSV is not redistributed.

## Matched original results

| Model | Accuracy | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + SMOTE | 97.37% | 5.30% | 87.37% | 10.00% | 0.6750 | 0.9626 |
| Random Forest (class-weighted) | 99.95% | 95.83% | 72.63% | 82.63% | 0.8106 | 0.9338 |

Confusion matrices (TN / FP / FN / TP): 55,169 / 1,482 / 12 / 83 and 56,648 / 3 / 26 / 69 respectively. All rounded historical scores and counts match.

Evidence: [exact metrics](notebook_metrics.csv) · [environment and split metadata](notebook_run_metadata.json) · [executed notebook](../Credit_Card_Fraud_Detection_Professional.ipynb).

## Re-run

Place the source file at `data/creditcard.csv` and use Python 3.12:

```bash
python -m pip install -r requirements-notebook.txt
python scripts/run_professional_notebook.py
```

The runner saves a notebook with outputs, aggregate figure files, a metrics CSV and environment metadata in `outputs/notebook_reproduction/`. Running the cells in Jupyter with the same dependencies is also supported.

## Validation boundary

This confirms reproducibility of the original fixed educational baseline on its documented 80/20 stratified split (56,746 test examples, 95 fraud cases). It does not prove performance on new future transactions; the historical holdout had already been examined. Temporal validation, independent data, training-only hyperparameter selection, calibration, and deployment governance remain separate research and engineering work. The older leakage-prone exploratory notebook is archival and is not a valid benchmark.
