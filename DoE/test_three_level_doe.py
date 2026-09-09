from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregate_residual_mlp_three_level_confirmation import aggregate_confirmation
from generate_residual_mlp_three_level_design import (
    FIXED_FACTORS,
    THREE_LEVEL_FACTORS,
    generate_design,
)
from stp_baseline.doe import expand_doe_runs


class ThreeLevelDoETest(unittest.TestCase):
    def test_design_has_243_unique_balanced_configurations(self) -> None:
        design = generate_design()

        self.assertEqual(len(design), 3 ** len(THREE_LEVEL_FACTORS))
        self.assertEqual(design["configuration_id"].nunique(), len(design))
        for factor, levels in THREE_LEVEL_FACTORS.items():
            self.assertEqual(set(design[factor]), set(levels))
            self.assertTrue((design[factor].value_counts() == 81).all())
        for factor, value in FIXED_FACTORS.items():
            self.assertTrue((design[factor] == value).all())

    def test_seed_expansion_has_729_unique_run_ids(self) -> None:
        runs = expand_doe_runs(generate_design(), seeds=[20260624, 20260625, 20260626])

        self.assertEqual(len(runs), 729)
        self.assertEqual(runs["run_id"].nunique(), 729)
        self.assertTrue((runs.groupby("configuration_id").size() == 3).all())

    def test_confirmation_aggregates_ten_seeds(self) -> None:
        design = generate_design().head(1)
        screening = expand_doe_runs(design, seeds=[1, 2, 3])
        confirmation = expand_doe_runs(design, seeds=[4, 5, 6, 7, 8, 9, 10])
        screening["status"] = "completed"
        confirmation["status"] = "completed"
        screening["validation_error"] = [1.0, 2.0, 3.0]
        confirmation["validation_error"] = [float(value) for value in range(4, 11)]

        runs, summary = aggregate_confirmation(screening, confirmation, expected_seed_count=10)

        self.assertEqual(len(runs), 10)
        self.assertEqual(summary.loc[0, "seed_count"], 10)
        self.assertAlmostEqual(summary.loc[0, "mean_validation_error"], 5.5)
        self.assertEqual(summary.loc[0, "selection_seed_count"], 3)
        self.assertEqual(summary.loc[0, "confirmation_seed_count"], 7)
        self.assertAlmostEqual(summary.loc[0, "selection_mean_validation_error"], 2.0)
        self.assertAlmostEqual(summary.loc[0, "confirmation_mean_validation_error"], 7.0)


if __name__ == "__main__":
    unittest.main()
