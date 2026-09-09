from __future__ import annotations

import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stp_baseline.doe import (
    DOE_FACTOR_COLUMNS,
    aggregate_doe_runs,
    expand_doe_runs,
    generate_full_factorial_design,
    read_doe_design,
)
from stp_baseline.hyperparameter_grid import TorchResidualMLPGridConfig
from grid_search_torch_residual_mlp import (
    DOE_RUN_COLUMNS,
    ScheduledRun,
    build_doe_runs_from_args,
    doe_row_for_schedule,
    write_doe_runs_csv,
)


class DoETest(unittest.TestCase):
    def test_full_factorial_design_has_all_balanced_configurations(self) -> None:
        design = generate_full_factorial_design()

        expected_configuration_count = 2 ** len(DOE_FACTOR_COLUMNS)
        self.assertEqual(len(design), expected_configuration_count)
        self.assertEqual(design["configuration_id"].nunique(), expected_configuration_count)
        for factor in DOE_FACTOR_COLUMNS:
            self.assertEqual(design[factor].nunique(), 2)
            self.assertEqual(design[factor].value_counts().tolist(), [512, 512])

    def test_read_design_validates_columns_and_preserves_factor_values(self) -> None:
        design = generate_full_factorial_design().head(2)
        with self.subTest("valid design"):
            with self._temporary_csv(design) as path:
                loaded = read_doe_design(path)
            self.assertEqual(loaded.to_dict("records"), design.to_dict("records"))

        with self.subTest("missing factor"):
            with self._temporary_csv(design.drop(columns=["dropout"])) as path:
                with self.assertRaisesRegex(ValueError, "dropout"):
                    read_doe_design(path)

    def test_runner_rejects_a_non_full_factorial_design(self) -> None:
        partial_design = generate_full_factorial_design().head(64)
        with self._temporary_csv(partial_design) as path:
            with self.assertRaisesRegex(ValueError, "1024 configurations"):
                build_doe_runs_from_args(
                    Namespace(
                        design_csv=path,
                        doe_design_type="full_factorial",
                        seeds=[20260624, 20260625, 20260626],
                        max_runs=None,
                    )
                )

    def test_runner_accepts_a_custom_partial_design(self) -> None:
        partial_design = generate_full_factorial_design().head(2)
        with self._temporary_csv(partial_design) as path:
            runs = build_doe_runs_from_args(
                Namespace(
                    design_csv=path,
                    doe_design_type="custom",
                    seeds=[20260627, 20260628],
                    max_runs=None,
                )
            )

        self.assertEqual(len(runs), 4)
        self.assertEqual(runs[0].run_id, "doe-0001-seed-20260627")
        self.assertEqual(runs[-1].run_id, "doe-0002-seed-20260628")

    def test_seed_expansion_creates_unique_run_ids(self) -> None:
        design = generate_full_factorial_design()

        runs = expand_doe_runs(design, seeds=[20260624, 20260625, 20260626])

        self.assertEqual(len(runs), 3072)
        self.assertEqual(runs["run_id"].nunique(), 3072)
        self.assertTrue((runs.groupby("configuration_id").size() == 3).all())
        self.assertEqual(list(runs.columns[:3]), ["run_id", "configuration_id", "seed"])
        self.assertEqual(list(runs.columns[3:]), DOE_FACTOR_COLUMNS)

    def test_aggregate_runs_calculates_mean_std_and_seed_count(self) -> None:
        design = generate_full_factorial_design().head(1)
        runs = expand_doe_runs(design, seeds=[1, 2, 3])
        runs["validation_error"] = [1.0, 2.0, 3.0]
        runs["final_validation_loss"] = [4.0, 5.0, 6.0]
        runs["final_train_loss"] = [7.0, 8.0, 9.0]
        runs["best_epoch"] = [10, 11, 12]
        runs["alpha"] = [0.75, 0.75, 0.75]
        runs["baseline_error"] = [3.5, 3.5, 3.5]
        runs["status"] = "completed"

        summary = aggregate_doe_runs(runs)

        self.assertEqual(len(summary), 1)
        self.assertEqual(summary.loc[0, "seed_count"], 3)
        self.assertEqual(summary.loc[0, "mean_validation_error"], 2.0)
        self.assertAlmostEqual(summary.loc[0, "std_validation_error"], 1.0)
        self.assertEqual(summary.loc[0, "mean_best_epoch"], 11.0)

    def test_runs_csv_preserves_configuration_and_all_hyperparameters(self) -> None:
        record = expand_doe_runs(generate_full_factorial_design().head(1), seeds=[20260624]).iloc[0]
        schedule = ScheduledRun(
            run_index=1,
            run_id=str(record["run_id"]),
            configuration_id=str(record["configuration_id"]),
            config=TorchResidualMLPGridConfig(
                history_frames=int(record["history_frames"]),
                hidden_size=int(record["hidden_size"]),
                num_layers=int(record["num_layers"]),
                dropout=float(record["dropout"]),
                residual_scale=float(record["residual_scale"]),
                batch_size=int(record["batch_size"]),
                learning_rate=float(record["learning_rate"]),
                weight_decay=float(record["weight_decay"]),
                endpoint_weight=float(record["endpoint_weight"]),
                mse_weight=float(record["mse_weight"]),
                seed=int(record["seed"]),
            ),
        )
        row = doe_row_for_schedule(schedule)
        row.update({"status": "completed", "validation_error": 1.23})

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "runs.csv"
            write_doe_runs_csv(path, {str(schedule.run_id): row})
            written = pd.read_csv(path)

        self.assertEqual(written.columns.tolist(), DOE_RUN_COLUMNS)
        self.assertEqual(written.loc[0, "configuration_id"], schedule.configuration_id)
        self.assertEqual(written.loc[0, "run_id"], schedule.run_id)
        for factor in DOE_FACTOR_COLUMNS:
            self.assertEqual(written.loc[0, factor], record[factor])

    class _temporary_csv:
        def __init__(self, dataframe: pd.DataFrame) -> None:
            self.dataframe = dataframe
            self.path = Path(__file__).with_name("_temporary_doe_design.csv")

        def __enter__(self) -> Path:
            self.dataframe.to_csv(self.path, index=False)
            return self.path

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            self.path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
