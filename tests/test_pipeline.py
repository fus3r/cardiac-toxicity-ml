import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "DL"))

import dl_cardiac as dl  # noqa: E402


class PipelineSmokeTests(unittest.TestCase):
    def test_scatter_to_grid_aggregates_duplicate_coordinates(self):
        points = pd.DataFrame({
            "x": [dl.X0, dl.X0, dl.X0 + dl.STEP],
            "y": [dl.Y0, dl.Y0, dl.Y0],
            "z": [dl.Z0, dl.Z0, dl.Z0],
            "ID2013A": [2.0, 4.0, 9.0],
        })
        grid = dl.scatter_to_grid(points)
        self.assertEqual(grid.shape, dl.GRID_SHAPE)
        self.assertEqual(float(grid[0, 0, 0]), 3.0)
        self.assertEqual(float(grid[1, 0, 0]), 9.0)

    def test_clinical_preprocessing_is_fit_on_training_rows(self):
        train = pd.DataFrame({
            "mean": [1.0, 2.0, 3.0, 4.0],
            "iccc_type": ["A", "A", "B", "B"],
        })
        holdout = pd.DataFrame({"mean": [10_000.0], "iccc_type": ["C"]})
        prep = dl.ClinicalPrep(["mean", "iccc_type"])
        transformed_train = prep.fit_transform(train)
        transformed_holdout = prep.transform(holdout)

        self.assertAlmostEqual(float(transformed_train[:, 0].mean()), 0.0, places=6)
        self.assertEqual(transformed_holdout.shape[1], transformed_train.shape[1])
        self.assertNotIn("iccc_type_C", prep.columns)

    def test_voxel_preprocessing_does_not_see_holdout(self):
        grids = np.zeros((3, *dl.GRID_SHAPE), dtype=np.float32)
        grids[0, 0, 0, 0] = 1.0
        grids[1, 0, 0, 0] = 2.0
        grids[2, 1, 1, 1] = 10_000.0

        scale, mask = dl.fit_voxel_preprocessing(
            grids, np.array([0, 1]), use_active_mask=True)

        train_voxel = np.ravel_multi_index((0, 0, 0), dl.GRID_SHAPE)
        holdout_only_voxel = np.ravel_multi_index((1, 1, 1), dl.GRID_SHAPE)
        self.assertLess(scale, 2.1)
        self.assertIn(train_voxel, mask)
        self.assertNotIn(holdout_only_voxel, mask)

    def test_internal_split_is_stratified(self):
        y = np.array([0, 1] * 20)
        fit, validation = dl.make_internal_validation_split(
            np.arange(len(y)), y, val_fraction=0.2, random_state=7)
        self.assertTrue(set(fit).isdisjoint(validation))
        self.assertEqual(set(np.unique(y[fit])), {0, 1})
        self.assertEqual(set(np.unique(y[validation])), {0, 1})
        self.assertAlmostEqual(float(y[validation].mean()), 0.5, places=2)

    def test_group_aware_internal_split_keeps_centres_disjoint(self):
        df, _ = dl.build_synthetic_dataset(48, seed=7)
        y = df[dl.TARGET].to_numpy()
        groups = df["ctr"].to_numpy()
        fit, validation = dl.make_internal_validation_split(
            np.arange(len(df)),
            y,
            groups=groups,
            val_fraction=0.2,
            random_state=7,
        )
        self.assertTrue(set(groups[fit]).isdisjoint(groups[validation]))
        self.assertEqual(set(np.unique(y[fit])), {0, 1})
        self.assertEqual(set(np.unique(y[validation])), {0, 1})


if __name__ == "__main__":
    unittest.main()
