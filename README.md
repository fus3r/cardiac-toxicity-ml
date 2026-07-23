# Cardiac Toxicity after Thoracic Radiotherapy

[![smoke](https://github.com/fus3r/cardiac-toxicity-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/fus3r/cardiac-toxicity-ml/actions/workflows/ci.yml)

This repository is a public snapshot of CentraleSupélec project P15, completed
with INSERM and Gustave Roussy using the French Childhood Cancer Survivors Study
(FCCSS). The project team is Ayoub Chikri, Thibault Cohen, Riad Darwish, Carl
Kairouz and Hugo Likaj. Rodrigue Allodji supervised the work.

The source is available for inspection, but it is not open source. The code is
all rights reserved. Reuse requires permission from the authors and supervisor.
Patient data is confidential and is not included. See [`LICENSE`](LICENSE) and
[`data/README.md`](data/README.md).

## Established findings

The analysis covers 1,375 survivors of childhood cancer treated with thoracic
radiotherapy. It includes 236 severe cardiac events (17.2%) and a median
follow-up of about 32 years.

| Model | Evaluation | Result |
|---|---|---|
| Random Forest, five clinical variables | stratified 5-fold cross-validation, with a separate nested 5 x 3 selection check | ROC-AUC 0.770 +/- 0.047 |
| Cox proportional hazards, three covariates | cross-validated survival analysis | C-index 0.739 +/- 0.018 |

Mean heart dose carries the strongest signal. The clinical models also use year
and age at diagnosis, cancer type, and anthracycline exposure. Class weighting
handles the outcome imbalance; the pipeline does not synthesize patients with
SMOTE.

## Spatial analysis

The 3D result is not finished. The published CNN, MedicalNet and Grad-CAM
figures came from an older registration guided by the dose image. They are kept
as preliminary records and are not final evidence that spatial dose improves
prediction.

Registration on the heart mask improved mean Dice from 0.62 to 0.92. The full
cohort is being regenerated on that geometry before the deep models are run
again. No corrected deep-learning effect size or p-value is reported.

Grad-CAM is used as a model-sensitivity display. It indicates which input
regions affect a network score. It does not locate the biological source of
cardiac risk or identify a treatment target.

## Individual contribution

Riad Darwish was responsible for the machine-learning workstream within the
five-student project. That work covers the clinical classification and Cox
baselines, validation and leakage checks, the 3D models, and the
anatomy-guided rerun. The cohort, clinical framing and final report are team
work produced with the partner institutions.

## Run the public smoke test

The confidential FCCSS files are not needed for the software check. A
deterministic synthetic cohort uses the same preprocessing, splitting and
training interfaces.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-smoke.txt
make test
make smoke
```

`make smoke` runs a small CPU experiment and writes
`results/synthetic_smoke.json`. Its numbers only confirm that the public
pipeline executes and records the expected protocol. They are not clinical
results.

## Evaluation rules

The current deep-learning entry points enforce these constraints:

- Each outer fold learns its active-voxel mask from its fit rows only.
- Dose scaling uses the non-zero p99 from the same fit rows.
- Early stopping uses a stratified internal validation split, never the outer
  test fold.
- Group-aware cross-validation keeps treatment centres separate in the outer
  split and the early-stopping split.
- The hybrid comparison names its primary classifier before the paired
  bootstrap. Any better classifier found afterwards is labelled exploratory.

The tests include voxels and dose outliers that occur only in the holdout. A
global preprocessing regression therefore fails the test suite.

## Repository map

```text
.
├── data/             confidential-data contract and synthetic cohort notes
├── EDA/notebooks/    exploration, clinical classification and survival
├── rescaling/        registration to a shared 3D atlas
├── DL/               MLP, 3D CNN, MedicalNet and activation maps
├── reports/figures/  selected clinical and preliminary 3D figures
├── results/          versioned synthetic smoke result
└── tests/            split, preprocessing and pipeline checks
```

## Full environment

Python 3.13 is the reference version.

```bash
make setup
```

The Conda specification is in `environment.yml`. Clinical and dosimetry files
must come from the project supervisor and follow the layout described in
[`data/README.md`](data/README.md).

To regenerate anatomy-guided registrations:

```bash
python -u rescaling/regen_corrected_parallel.py --n_jobs 12
```

To run the current 3D entry point:

```bash
python DL/dl_cardiac.py --model cnn3d --features clinical --data mask
python DL/dl_cardiac.py --model cnn3d --features clinical --data mask --cv group
```

MedicalNet uses a ResNet-18 checkpoint from
[`TencentMedicalNet/MedicalNet-Resnet18`](https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet18).
The downloader pins the repository revision and verifies SHA-256
`61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4`.
Pass `--weights none` for random initialization or provide a checkpoint path.

## Limits

- The anatomy-guided 3D cohort and its downstream models are still being
  recomputed.
- A public clone cannot reproduce clinical results without the confidential
  FCCSS files.
- Two patients have an entirely null dose, so several dose metrics are
  undefined for them.
- A patient-level bootstrap over out-of-fold predictions is not external
  validation and does not retrain the model inside every bootstrap replicate.

## References

- Chounta S., Allodji R., et al. "Dosiomics-Based Prediction of
  Radiation-Induced Valvulopathy after Childhood Cancer", *Cancers*, 2023.
  DOI: 10.3390/cancers15123107
- Bentriou M., Letort V., et al. "Combining dosiomics and machine learning
  methods for predicting severe cardiac diseases in childhood cancer survivors:
  the FCCSS", *Frontiers in Oncology*, 2024.
  DOI: 10.3389/fonc.2024.1241221
