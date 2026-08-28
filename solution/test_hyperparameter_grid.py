from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stp_baseline.hyperparameter_grid import (
    GridSearchResult,
    TorchResidualMLPGridConfig,
    build_grid_report,
    expand_torch_residual_grid,
    rank_grid_results,
)


class HyperparameterGridTest(unittest.TestCase):
    def test_expand_torch_residual_grid_builds_cartesian_product(self) -> None:
        configs = expand_torch_residual_grid(
            history_frames=[6],
            hidden_sizes=[128, 256],
            num_layers=[2],
            dropouts=[0.0, 0.1],
            residual_scales=[0.18],
            batch_sizes=[64],
            learning_rates=[0.001],
            weight_decays=[0.0001],
            endpoint_weights=[0.1],
            mse_weights=[0.02],
            seeds=[2026],
        )

        self.assertEqual(len(configs), 4)
        self.assertEqual(
            configs[0],
            TorchResidualMLPGridConfig(
                history_frames=6,
                hidden_size=128,
                num_layers=2,
                dropout=0.0,
                residual_scale=0.18,
                batch_size=64,
                learning_rate=0.001,
                weight_decay=0.0001,
                endpoint_weight=0.1,
                mse_weight=0.02,
                seed=2026,
            ),
        )
        self.assertEqual(configs[-1].hidden_size, 256)
        self.assertEqual(configs[-1].dropout, 0.1)

    def test_rank_grid_results_prefers_lower_error_then_lower_validation_loss(self) -> None:
        config = TorchResidualMLPGridConfig(
            history_frames=6,
            hidden_size=128,
            num_layers=2,
            dropout=0.0,
            residual_scale=0.18,
            batch_size=64,
            learning_rate=0.001,
            weight_decay=0.0001,
            endpoint_weight=0.1,
            mse_weight=0.02,
            seed=2026,
        )
        worse = GridSearchResult(1, config, 0.5, 0.2, 0.40, 0.30, 6, None)
        better = GridSearchResult(2, config, 0.5, 0.2, 0.35, 0.31, 6, None)
        best = GridSearchResult(3, config, 0.7, 0.2, 0.35, 0.20, 5, None)

        ranked = rank_grid_results([worse, better, best])

        self.assertEqual([result.run_index for result in ranked], [3, 2, 1])

    def test_build_grid_report_includes_best_config_and_rows(self) -> None:
        config = TorchResidualMLPGridConfig(
            history_frames=6,
            hidden_size=128,
            num_layers=2,
            dropout=0.0,
            residual_scale=0.18,
            batch_size=64,
            learning_rate=0.001,
            weight_decay=0.0001,
            endpoint_weight=0.1,
            mse_weight=0.02,
            seed=2026,
        )
        result = GridSearchResult(1, config, 0.5, 0.2, 0.40, 0.30, 6, Path("best.pt"))

        report = build_grid_report([result], baseline_error=0.55)

        self.assertIn("Best validation error: `0.4000`", report)
        self.assertIn("hidden_size=128", report)
        self.assertIn("| 1 | 0.4000 | 0.500 |", report)


if __name__ == "__main__":
    unittest.main()
