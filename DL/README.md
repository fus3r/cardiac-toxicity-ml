# Deep-learning experiments

This directory contains models for severe cardiac-disease prediction from
registered 3D heart-dose matrices, with optional clinical variables.

## Current evidence

The available deep-learning and Grad-CAM outputs are preliminary. They use the
older dose-guided `ants` or `best` registration. The replacement registration
uses the heart mask and reached mean Dice 0.92, but the full cohort and models
have not yet been recomputed.

New commands default to `--data mask`. No corrected deep-learning effect size or
p-value is published. Grad-CAM is treated as model sensitivity, not as a causal
map of cardiac risk.

## Input grid

Projected patient files are point clouds. Their row order is not guaranteed to
match. `dl_cardiac.py` rebuilds a dense 47 x 47 x 32 grid from deterministic
`(x, y, z)` indices and averages duplicate coordinates.

| `--data` value | Registration | Use |
|---|---|---|
| `mask` | heart-mask guided | current recomputation target and default |
| `ants` | historical dose-guided ANTs | preliminary comparison only |
| `best` | historical per-patient choice | preliminary comparison only |
| `original` | original projection | preliminary comparison only |

## Main commands

```bash
python DL/dl_cardiac.py --model cnn3d --features clinical --data mask
python DL/dl_cardiac.py --model mlp --features none --data mask
python DL/dl_cardiac.py --model cnn3d --features clinical --data mask --cv group
```

Clinical feature sets are `none`, `clinical`, `clin_nomean`, `mean_only` and
`clinical_plus`.

Every model uses the same evaluation contract. Imputation, one-hot columns and
scaling are fit on training rows. The MLP learns its active-voxel mask and dose
p99 on training grids. Early stopping has its own stratified split. With
`--cv group`, treatment centres stay separate in both outer validation and
early stopping.

## Public software check

```bash
make test
make smoke
```

The smoke command uses the synthetic cohort under `data/synthetic/` and writes
`results/synthetic_smoke.json`. It tests the code path only.

## MedicalNet weights

`dl_mednet.py` uses MONAI's 3D ResNet-18 architecture.

```bash
python DL/dl_mednet.py --data mask --weights medicalnet
python DL/dl_mednet.py --data mask --weights none
python DL/dl_mednet.py --data mask --weights /path/to/checkpoint.pth
```

The `medicalnet` option downloads `resnet_18_23dataset.pth` from a pinned
Hugging Face revision and verifies this SHA-256 digest:

```text
61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4
```

The JSON output records the URL, revision and digest. The 132 MB checkpoint is
not redistributed by this all-rights-reserved repository.

## Files

| File | Purpose |
|---|---|
| `dl_cardiac.py` | shared MLP and 3D CNN training path |
| `dl_mednet.py` | MedicalNet ResNet-18 and checkpoint handling |
| `activation_map.py`, `render_activation_fig.py` | Grad-CAM calculation and rendering |
| `ablation_mean.py`, `fold_analysis.py` | ablations and fold diagnostics |
| `hybrid_fusion.py` | clinical and image fusion with a named primary classifier |
| `run_all.py`, `run_corrected.py` | experiment orchestration |
| `compare_all.py` | descriptive comparisons, not final inference |

Generated caches and figures live under `DL/cache/` and `DL/figures/` and are
not versioned.
