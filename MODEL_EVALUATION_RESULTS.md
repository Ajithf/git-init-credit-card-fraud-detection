# Previously Reported Model Evaluation Results

> **Update — 21 December 2026:** The class-weighted Random Forest was reproduced on the uploaded CSV with matching rounded scores and confusion matrix. A separate class-weighted Logistic Regression also ran successfully. See the [new real-data results](results/README.md); the historical SMOTE result remains unverified.

> **Verification status — 20 December 2026:** The numerical results below were already published in the project materials, but the professional notebook in this repository currently has no saved execution outputs and the source CSV is not committed. They are recorded here as historical reported results, not independently reproduced results from this audit. Re-run with the authorised dataset before claiming them as verified.

**Dataset:** user-provided `creditcard.csv`  
**Evaluation date:** 5 December 2026  
**Random seed:** 42  
**Split:** stratified 80% training / 20% test  
**Duplicate handling:** removed exact duplicate rows before splitting  
**Missing values:** none

## Dataset audit

| Check | Result |
|---|---:|
| Original rows | 284,807 |
| Columns | 31 |
| Exact duplicate rows removed | 1,081 |
| Rows after duplicate removal | 283,726 |
| Legitimate transactions after cleaning | 283,253 |
| Fraudulent transactions after cleaning | 473 |
| Training rows | 226,980 |
| Test rows | 56,746 |
| Fraud cases in test set | 95 |

## Previously reported holdout results (reproduction pending)

| Model | Accuracy | Precision | Recall | F1-score | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + SMOTE | 0.9737 | 0.0530 | 0.8737 | 0.1000 | 0.6750 | 0.9626 |
| Random Forest (class-weighted) | 0.9995 | 0.9583 | 0.7263 | 0.8263 | 0.8106 | 0.9338 |

## Confusion matrices

Counts are TN / FP / FN / TP.

- Logistic Regression + SMOTE: 55,169 / 1,482 / 12 / 83.
- Random Forest (class-weighted): 56,648 / 3 / 26 / 69.

## Interpretation

Logistic Regression + SMOTE identified 83 of 95 fraud cases (87.4% recall), but generated 1,482 false positives. The class-weighted Random Forest identified 69 fraud cases (72.6% recall) and generated 3 false positives. Random Forest achieved higher precision (95.8%) and average precision (0.8106); Logistic Regression achieved higher recall (87.4%).

The preferred operating point depends on the relative cost of missed fraud and false alarms. Accuracy should not be used alone for this imbalanced classification task.

## Method and limitations

The professional notebook's current code separates the data before applying SMOTE inside the Logistic Regression training pipeline. However, its current GitHub copy has five code cells and zero saved outputs, so the numerical table above cannot be verified from notebook outputs in the repository at present.

The stratified test set was not resampled. SMOTE was applied only inside the Logistic Regression training pipeline. The Random Forest used `class_weight="balanced_subsample"` on the original imbalanced training data; it did **not** use SMOTE. Both models were evaluated on the same untouched holdout split.

These are baseline results from one random stratified split, not proof of production readiness. Further work should include cross-validation, threshold selection on validation data, temporal validation, calibration, cost-based evaluation and monitoring. Removing exact duplicates reduces identical-record overlap but does not establish that the data is free from every possible form of leakage.


## Legacy exploratory notebook — leakage warning

The separate `Credit_card.ipynb` contains an earlier experiment that scales the entire feature matrix before splitting. It also applies SMOTE to the full dataset and only then creates a train/test split of the resampled data. This allows information derived from future test observations into preprocessing/resampling and produces an artificial test distribution. Results from those cells must not be treated as unbiased holdout estimates. The reported table above is associated with the later professional workflow in the written report, but still requires an actual fresh run because its notebook has no saved outputs.