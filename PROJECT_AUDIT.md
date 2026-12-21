# Credit Card Fraud Detection — Project Audit

> **Final reproduction follow-up — 21 December 2026:** Both original professional notebook models ran successfully on the uploaded dataset, whose SHA-256 also matches the upstream Kaggle Worldline/ULB CSV. All five code cells completed and matching metrics, confusion matrices and stored aggregate outputs are available. See [reproduction evidence](results/NOTEBOOK_REPRODUCTION.md). The rest of this document is the preserved 20 December audit and describes the earlier state, not the current status.

**Repository:** [Ajithf/git-init-credit-card-fraud-detection](https://github.com/Ajithf/git-init-credit-card-fraud-detection)  
**Portfolio author shown in repository:** Ajith Francis Santhiyagu  
**Audit date:** 20 December 2026

## Repository ownership and contents

The repository is owned by the GitHub account `Ajithf`, whose connected profile name is Ajith Francis Santhiyagu. The repository includes a professional methodology notebook, an older exploratory notebook, an architecture note, an evaluation report, a CSV of reported metrics, a static project website and a GitHub Actions workflow.

## Professional notebook status

The professional notebook contains **13 total cells, 5 code cells and zero saved code execution counts or outputs** in its current GitHub copy. Its code documents the intended methodology:

- exact duplicate removal before a stratified train/test split;
- an untouched test set with the natural class distribution;
- StandardScaler and SMOTE inside the Logistic Regression training pipeline only;
- class-weighted Random Forest without SMOTE;
- precision, recall, F1, average precision, ROC-AUC and confusion-matrix evaluation.

The implementation is methodologically much stronger than the older exploratory experiment. However, the numerical values in the report, README, CSV and website cannot be independently reproduced from the committed professional notebook because there are no saved outputs. The source `creditcard.csv` is also not committed. Treat the listed scores as **previously reported baseline figures pending reproduction**, not verified results from this audit.

## Legacy exploratory notebook warning

The older `Credit_card.ipynb` contains 96 cells, including 70 code cells and many saved visual/data outputs, but no saved code execution counts. The following issues were identified in its code:

1. It applies `StandardScaler().fit_transform(X)` to the complete feature matrix before splitting. The scaler therefore learns statistics from rows later used in evaluation.
2. It performs `SMOTE.fit_resample(X, y)` on the complete dataset and only then creates a train/test split of the resampled data. Synthetic examples can therefore be influenced by observations that end up in the test partition.
3. This changes the class distribution of the test set and means the evaluation is not an unbiased estimate of performance on naturally distributed future transactions.
4. The exploratory notebook also contains separate experiments and dataset transformations, so its outputs must not be conflated with the later professional notebook's reported results.

**Conclusion:** do not cite the legacy notebook's resampled-test metrics as valid holdout performance. Use the professional notebook's split-before-resampling code and rerun it with the authorised source CSV.

## Previously reported performance figures

The README, evaluation report and `model_evaluation_results.csv` publish the following results:

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Logistic Regression + SMOTE | 5.30% | 87.37% | 10.00% |
| Class-weighted Random Forest | 95.83% | 72.63% | 82.63% |

Those values are consistent across the written report and CSV, but consistency across static files is not the same as independent reproducibility. The professional notebook needs to be executed on the actual source dataset and its resulting metrics checked against these values.

## Automated checks

The latest available GitHub Actions runs for this repository on 5 December 2026 passed. The workflow checks website HTML and project-file structure; it does not execute the machine-learning notebook or reproduce the reported model metrics.

## Steps required for a fully evidenced project

- Obtain the same authorised `creditcard.csv` dataset used for the reported table.
- Run the professional notebook from a clean environment.
- Save notebook outputs, including dataset audit, split sizes, model metrics and confusion matrices.
- Compare the new output with the reported CSV and explain any differences.
- Consider time-based validation, cross-validation, threshold selection, probability calibration and a cost-based evaluation before making stronger performance claims.

Do not publish the historical figures as freshly verified results until this rerun is complete.
