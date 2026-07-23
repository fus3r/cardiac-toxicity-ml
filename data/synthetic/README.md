# Synthetic smoke cohort

`DL.dl_cardiac.build_synthetic_dataset` builds a deterministic cohort in memory.
It has artificial clinical variables, treatment-centre groups and sparse
47 x 47 x 32 dose grids. No value comes from an FCCSS patient.

The cohort exercises dense-grid construction, clinical preprocessing,
group-disjoint splitting, fold-local voxel masking, dose scaling, CPU training
and JSON serialization.

Run it with:

```bash
make smoke
```

The resulting
[`results/synthetic_smoke.json`](../../results/synthetic_smoke.json) is a
software check, not a scientific benchmark.
