# Exploratory analysis and clinical models

Run the notebooks from the repository root:

```bash
jupyter lab EDA/notebooks
```

| Notebook | Contents |
|---|---|
| `01_EDA.ipynb` | distributions, missing values, temporal structure and correlations |
| `02_Classification.ipynb` | feature selection, clinical classifiers, cross-validation, ROC and precision-recall curves |
| `03_Survival.ipynb` | Kaplan-Meier estimates and a Cox proportional-hazards model |
| `04_3D_Analysis.ipynb` | initial inspection of dose matrices, slices and dose-volume histograms |

The notebooks write generated figures to `EDA/figures/`. A small selection is
copied to `reports/figures/` for browsing.

The retained clinical predictors are mean heart dose, diagnosis year, age at
diagnosis, cancer type and anthracycline exposure. Sex was removed after the
ablation showed no added predictive value in this cohort. Class weighting is
used instead of SMOTE.

The established summary results are ROC-AUC 0.770 +/- 0.047 for the five-variable
Random Forest and C-index 0.739 +/- 0.018 for the Cox model.
