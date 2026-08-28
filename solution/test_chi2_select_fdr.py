from __future__ import annotations

import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chi2_select_fdr_features import (
    non_negative_minmax,
    selected_feature_names,
)


class Chi2SelectFdrFeaturesTest(unittest.TestCase):
    def test_non_negative_minmax_scales_columns_independently(self) -> None:
        x = np.array(
            [
                [-5.0, 10.0, 3.0],
                [0.0, 20.0, 3.0],
                [5.0, 30.0, 3.0],
            ]
        )

        scaled = non_negative_minmax(x)

        np.testing.assert_allclose(
            scaled,
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.5, 0.5, 0.0],
                    [1.0, 1.0, 0.0],
                ]
            ),
        )

    def test_selected_feature_names_uses_boolean_support_mask(self) -> None:
        names = ["ball_x", "ball_y", "l9_x"]
        support = np.array([True, False, True])

        self.assertEqual(selected_feature_names(names, support), ["ball_x", "l9_x"])


if __name__ == "__main__":
    unittest.main()
