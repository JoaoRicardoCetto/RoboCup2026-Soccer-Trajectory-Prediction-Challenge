from __future__ import annotations

import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyperparameter_analysis import (
    best_observed_configurations,
    refinement_report,
    response_surface_analysis,
)


class HyperparameterAnalysisTest(unittest.TestCase):
    def test_minimize_direction_prefers_lower_response(self) -> None:
        dataframe = pd.DataFrame(
            {
                "hidden_size": [128, 256, 192],
                "mean_validation_error": [3.1, 2.7, 2.9],
            }
        )
        out_dir = Path(__file__).with_name("_analysis_test_output")
        out_dir.mkdir(exist_ok=True)
        try:
            best = best_observed_configurations(
                dataframe,
                ["hidden_size"],
                "mean_validation_error",
                out_dir,
                response_direction="minimize",
            )
            refinement = refinement_report(
                dataframe,
                ["hidden_size"],
                "mean_validation_error",
                pd.DataFrame({"factor": ["hidden_size"], "evidence_score": [1.0]}),
                out_dir,
                response_direction="minimize",
            )
        finally:
            for path in out_dir.glob("*"):
                path.unlink()
            out_dir.rmdir()

        self.assertEqual(best.iloc[0]["hidden_size"], 256)
        self.assertEqual(refinement["best_observed_configuration"]["hidden_size"], 256)

    def test_response_surface_detects_quadratic_term(self) -> None:
        rows = []
        levels = product(
            [1, 2, 3],
            [192, 224, 256],
            [0.085, 0.115, 0.130],
            [0.00050, 0.000708, 0.00100],
            [0.20, 0.24, 0.26],
            [20260624, 20260625, 20260626],
        )
        for index, (layers, hidden, dropout, learning_rate, residual_scale, seed) in enumerate(levels):
            x_dropout = (dropout - 0.115) / 0.015
            x_learning_rate = (np.log10(learning_rate) - np.log10(0.000708)) / 0.15
            x_residual = (residual_scale - 0.24) / 0.02
            noise = 0.0005 * ((index * 7) % 5 - 2)
            rows.append(
                {
                    "configuration_id": f"cfg-{index // 3:03d}",
                    "seed": seed,
                    "num_layers": layers,
                    "hidden_size": hidden,
                    "dropout": dropout,
                    "learning_rate_log10": np.log10(learning_rate),
                    "residual_scale": residual_scale,
                    "validation_error": (
                        2.4
                        + 0.04 * x_dropout**2
                        + 0.02 * x_learning_rate * x_residual
                        + 0.01 * (layers - 2)
                        + noise
                    ),
                }
            )
        dataframe = pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as temporary_directory:
            fit, _, supported = response_surface_analysis(
                dataframe,
                "validation_error",
                ["hidden_size", "dropout", "learning_rate_log10", "residual_scale"],
                ["num_layers"],
                ["seed"],
                Path(temporary_directory),
            )

        linear_r2 = fit.loc[fit["model"] == "linear_main_effects", "r2_train"].iloc[0]
        quadratic_r2 = fit.loc[
            fit["model"] == "quadratic_response_surface", "r2_train"
        ].iloc[0]
        self.assertGreater(quadratic_r2, linear_r2 + 0.25)
        self.assertIn("continuous__dropout^2", supported["feature"].tolist())


if __name__ == "__main__":
    unittest.main()
