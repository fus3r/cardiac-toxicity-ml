# Registration of 3D heart-dose maps

Each patient is represented by a 3D heart point cloud with a dose value at each
point. Heart size, shape and position differ across patients. Registration puts
every patient into the space of a reference heart so the dose maps share a
common support.

The pipeline first estimates a transformation into the atlas space, then
projects dose values onto the atlas grid. The atlas is the patient closest to
the cohort median voxel count. Its identifier is not published.

## Implemented methods

The original path extracts an outer envelope, applies affine and deformable CPD
registration, then propagates the transformation through a thin-plate spline.
The ANTsPy path voxelizes the heart and registers two 3D images.

| Script | Purpose |
|---|---|
| `paths.py` | paths anchored to the repository root |
| `fonctions_annexes.py` | patient-file loading and cleaning |
| `original_rescaling.py` | CPD and thin-plate-spline registration |
| `antspy_rescaling.py` | ANTsPy registration |
| `final_rescaling.py` | projection onto the atlas grid |
| `metrique_rescaling.py` | geometry and dose metrics |
| `visualisation.py` | Plotly inspection tools |
| `regen_corrected_parallel.py` | parallel heart-mask registration |

Generated directories are not versioned:

| Directory | Contents |
|---|---|
| `original_csv_projected/` | projections from the original method |
| `ants_csv_projected/` | dose-guided ANTs projections |
| `ants_csv_transformed/` | transformed patients before projection |
| `best_score_csv/` | historical per-patient selection, retained for audit |
| `mask_csv_projected/` | heart-mask guided projections |

## Interpretation

The historical ANTs path registered dose images. That can align the irradiated
region while distorting heart geometry. The current path registers the heart
mask, then transports the dose. Mean Dice increased from 0.62 to 0.92.

The full `mask_csv_projected/` cohort and its downstream models are still being
regenerated. Existing deep-learning figures therefore belong to the older
registration.

Two patients have a null source dose, so dose-preservation metrics are undefined
for them. Inspect transformed geometry as well as the final projection; a
projection score alone can hide poor registration.
