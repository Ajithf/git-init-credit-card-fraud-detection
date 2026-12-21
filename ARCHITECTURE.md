# Project architecture

The historical professional notebook and the verified supplementary script share the same split-first approach. They differ in Logistic Regression class-imbalance handling.

```mermaid
flowchart TD
    A["Authorised local CSV"] --> B["Schema checks and exact-row deduplication"]
    B --> C["Stratified 80/20 split · seed 42"]
    C --> D["Training partition"]
    C --> E["Holdout partition · natural class balance"]
    D --> F["StandardScaler + class-weighted Logistic Regression"]
    D --> G["Class-weighted Random Forest"]
    F --> H["Predictions and probabilities"]
    G --> H
    E --> H
    H --> I["Precision · recall · F1 · AP · ROC-AUC · confusion matrix"]
```

This describes `scripts/train_models.py`, executed on 21 December 2026. See [results](results/README.md). The notebook instead uses StandardScaler + SMOTE + Logistic Regression, and the same class-weighted Random Forest. SMOTE is **never** applied to Random Forest or the holdout partition.

The independent feature-selection experiment (`scripts/feature_engineering.py`) fits scaling and ANOVA on training rows only, selecting 15 of 30 features. It is not part of the fixed all-feature baseline scores. Any future tuning must fit preprocessing within each CV training fold. Full-data EDA is descriptive only and not evidence of independent model selection.

This educational workflow is not a production payment decision service.
