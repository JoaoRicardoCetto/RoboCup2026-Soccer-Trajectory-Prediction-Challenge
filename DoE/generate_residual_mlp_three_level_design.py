"""Generate the three-level full-factorial residual MLP DoE."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from stp_baseline.doe import DOE_FACTOR_COLUMNS


THREE_LEVEL_FACTORS: dict[str, tuple[int | float, int | float, int | float]] = {
    "num_layers": (1, 2, 3),
    "hidden_size": (192, 224, 256),
    "dropout": (0.085, 0.115, 0.130),
    "learning_rate": (0.00050, 0.000708, 0.00100),
    "residual_scale": (0.20, 0.24, 0.26),
}

FIXED_FACTORS = {
    "history_frames": 4,
    "batch_size": 64,
    "weight_decay": 0.0005,
    "endpoint_weight": 0.10,
    "mse_weight": 0.02,
}


def generate_design() -> pd.DataFrame:
    """Generate every combination of the five selected three-level factors."""

    factor_names = list(THREE_LEVEL_FACTORS)
    rows: list[dict[str, int | float | str]] = []
    for index, levels in enumerate(itertools.product(range(3), repeat=len(factor_names)), start=1):
        selected = {
            factor: THREE_LEVEL_FACTORS[factor][level]
            for factor, level in zip(factor_names, levels, strict=True)
        }
        rows.append(
            {
                "configuration_id": f"three-level-{index:03d}",
                **FIXED_FACTORS,
                **selected,
            }
        )
    return pd.DataFrame(rows, columns=["configuration_id", *DOE_FACTOR_COLUMNS])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the residual MLP 3^5 DoE design.")
    parser.add_argument("--output", type=Path, required=True, help="Output design.csv path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    design = generate_design()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    design.to_csv(args.output, index=False)
    print(f"Wrote {len(design)} configurations to {args.output}")


if __name__ == "__main__":
    main()
