# Real-data baseline results — 21 December 2026

The portfolio maintenance run (AI-assisted) executed `scripts/train_models.py` against the uploaded `creditcard(1).csv`. The source CSV is kept private; these files contain aggregate results and reproducibility metadata only. The source file checksum matches the official [Worldline / ULB Kaggle release](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

> **Full original notebook reproduction:** both Logistic Regression + SMOTE and Random Forest matched their reported results. See [verified notebook outputs and provenance](NOTEBOOK_REPRODUCTION.md). This page documents the separate class-weighted comparison.

## Dataset and split

- 284,807 rows, 31 columns, zero missing values; 1,081 exact duplicate rows removed.
- 283,726 clean rows: 283,253 legitimate and 473 fraud (0.1667%).
- Seed 42, stratified 80/20: 226,980 train (378 fraud) and 56,746 test (95 fraud).
- No scaling or resampling before splitting. Both models use all 30 features; the Logistic Regression scaler fits training data only. Neither uses SMOTE in this supplementary run.

| Model | Accuracy | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (class-weighted) | 97.53% | 5.64% | 87.37% | 10.59% | 0.6719 | 0.9657 |
| Random Forest (class-weighted) | 99.95% | 95.83% | 72.63% | 82.63% | 0.8106 | 0.9338 |

Confusion matrix counts (TN / FP / FN / TP):
- Logistic Regression: 55,262 / 1,389 / 12 / 83.
- Random Forest: 56,648 / 3 / 26 / 69.

Random Forest reproduced the previously reported rounded scores and confusion matrix. The class-weighted Logistic Regression is a new alternative, not a reproduction of the previously reported SMOTE experiment. The Random Forest has better F1, precision and average precision on this split; Logistic Regression has higher recall. Thresholds were not tuned, and we do not claim a universally best model.

## Reproduce

From the repository root, in Python 3.12:

```bash
python -m pip install -r requirements-baselines.txt
python scripts/train_models.py --data data/creditcard.csv
python -m unittest discover -s tests -v
```

Compare `outputs/baselines/metrics.csv` and `run_metadata.json` with the committed files. The metadata records the dataset digest, versions and settings. Results may differ across library versions or input files.

## Limits

This is a fixed, single, previously examined stratified holdout split, not a prospectively independent or temporal validation. Exact-row deduplication and disjoint indices reduce leakage risk but do not prove its absence. The original SMOTE notebook was subsequently re-executed successfully; see [notebook reproduction](NOTEBOOK_REPRODUCTION.md). Cross-validation, training-only hyperparameter selection, calibration, cost-sensitive threshold selection and temporal validation remain future work.

## Descriptive exploratory analysis

The full cleaned dataset was inspected descriptively; these observations were not used to tune the fixed baseline.

- Average transaction amounts (source units, currency not verified): legitimate 88.41, fraud 123.87. Medians: 22.00 and 9.82 respectively. The difference between mean and median reflects skew.
- The strongest absolute feature correlations with the target included V17 (-0.3135), V14 (-0.2934), V12 (-0.2507) and V10 (-0.2070). Correlation is not causal evidence.
- Training-only ANOVA selected V1, V2, V3, V4, V5, V6, V7, V9, V10, V11, V12, V14, V16, V17 and V18. This separate experiment does not establish that 15 features outperform all 30.

![Class distribution on a logarithmic scale](figures/class_distribution.png)

![Amount distribution using shared bins and cap](figures/amount_distribution.png)

![Elapsed time distribution](figures/time_distribution.png)

To regenerate the visuals: `python scripts/explore_dataset.py --data data/creditcard.csv`.
