from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))

from stp_baseline.doe import DOE_FACTOR_COLUMNS, generate_full_factorial_design


class HyperparameterAnalysisIntegrationTest(unittest.TestCase):
    def test_analysis_accepts_aggregated_doe_csv_and_minimizes_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            summary = generate_full_factorial_design().sample(n=64, random_state=42).reset_index(drop=True)
            expected_best_configuration_id = summary.iloc[0]["configuration_id"]
            summary["seed_count"] = 3
            summary["mean_validation_error"] = np.arange(1, len(summary) + 1, dtype=float)
            summary["std_validation_error"] = 0.1
            summary_path = temporary_path / "configuration_summary.csv"
            output_dir = temporary_path / "analysis"
            summary.to_csv(summary_path, index=False)

            command = [
                sys.executable,
                str(ROOT / "DoE" / "hyperparameter_analysis.py"),
                "--input",
                str(summary_path),
                "--output-dir",
                str(output_dir),
                "--response",
                "mean_validation_error",
                "--response-direction",
                "minimize",
                "--factors",
                *DOE_FACTOR_COLUMNS,
                "--log-factors",
                "learning_rate",
                "weight_decay",
                "--top-k-interactions",
                "3",
                "--n-estimators",
                "20",
            ]
            completed = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            best = __import__("pandas").read_csv(output_dir / "02_best_observed_configurations.csv")
            self.assertEqual(best.iloc[0]["configuration_id"], expected_best_configuration_id)
            self.assertEqual(best.iloc[0]["mean_validation_error"], 1.0)


if __name__ == "__main__":
    unittest.main()
