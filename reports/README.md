# Figure index

These files are convenient copies of selected notebook and script outputs.
Their generating locations are `EDA/figures/` and `DL/figures/`.

## Clinical analysis

- `figures/eda_distribution_cible.png`: outcome counts.
- `figures/eda_boxplots_variables.png`: continuous variables by cardiac status.
- `figures/eda_matrice_correlation.png`: correlation matrix.
- `figures/eda_analyse_dosimetrique.png`: dose-volume indicators.
- `figures/eda_tendances_temporelles.png`: diagnosis-period trends.
- `figures/classification_roc_pr.png`: cross-validated ROC and
  precision-recall curves.
- `figures/classification_importance_variables.png`: Random Forest importance.
- `figures/survie_kaplan_meier.png`: stratified Kaplan-Meier curves.
- `figures/survie_cox_forest_plot.png`: Cox-model hazard ratios.

## Dose geometry

- `figures/dose3d_histogramme_dvh.png`: dose-volume histogram.
- `figures/dose3d_visualisation.png`: 3D heart-dose display.

## Preliminary deep-learning figures

The files below predate the anatomy-guided cohort recomputation. Their labels
identify them as preliminary. They are not corrected performance results.
Grad-CAM is shown as model activation and has no causal or treatment-planning
interpretation.

- `figures/dl_courbe_apprentissage.png`: historical 3D CNN learning curves.
- `figures/dl_carte_activation_mask.png`: preliminary Grad-CAM output.
- `figures/dl_carte_activation_best.png`: preliminary Grad-CAM output from the
  historical per-patient registration choice.
