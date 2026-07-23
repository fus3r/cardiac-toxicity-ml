# Data contract

The analysis expects the following local files:

| Path | Contents |
|---|---|
| `RT_Thorax_v1.csv` | clinical table with 1,375 patients and 23 variables |
| `coeur_1k/` | one tab-separated 3D dose file per patient, with `x`, `y`, `z` and `ID2013A` columns |
| `coeur_1k_petit/` | a five-patient development subset |
| `synthetic/` | documentation for the public, non-clinical smoke cohort |

The variable dictionary is in
[`references/dictionnaire_donnees.md`](../references/dictionnaire_donnees.md).

## Confidentiality

FCCSS clinical and dosimetry data is confidential. Its use is limited to the
academic project and the applicable CNIL authorizations. Do not publish,
redistribute or reuse these files outside that scope.

`numcent` is a patient identifier and must not be shared, including in
pseudonymized form. No patient file is versioned in this repository. Obtain the
data from the supervisor and place it locally in the paths above.

The clinical table joins to each 3D dose file through `ctr` and `numcent`, which
also appear in the `coeur_1k/` filenames.
