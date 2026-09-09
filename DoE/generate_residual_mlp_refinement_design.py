"""Generate a central-composite local refinement design around the screening winner."""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from stp_baseline.doe import DOE_FACTOR_COLUMNS


FIXED_FACTORS = {
    "history_frames": 4,
    "num_layers": 2,
    "batch_size": 64,
    "weight_decay": 0.0005,
    "endpoint_weight": 0.10,
    "mse_weight": 0.02,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a four-factor central-composite residual MLP design.")
    parser.add_argument("--output", type=Path, required=True, help="Output design.csv path.")
    parser.add_argument("--center-points", type=int, default=3)
    return parser.parse_args()


def decode(codes: tuple[float, float, float, float]) -> dict[str, float | int]:
    hidden_code, dropout_code, learning_rate_code, residual_code = codes
    return {
        "hidden_size": int(round(256 + 32 * hidden_code)),
        "dropout": round(0.10 + 0.015 * dropout_code, 6),
        "learning_rate": 10 ** (-3.0 + 0.15 * learning_rate_code),
        "residual_scale": round(0.22 + 0.02 * residual_code, 6),
    }


def generate_design(center_points: int) -> pd.DataFrame:
    if center_points < 1:
        raise ValueError("center_points must be positive.")
    factor_codes = list(itertools.product((-1.0, 1.0), repeat=4))
    alpha = math.sqrt(4.0)
    axial_codes = []
    for index in range(4):
        for sign in (-1.0, 1.0):
            point = [0.0] * 4
            point[index] = sign * alpha
            axial_codes.append(tuple(point))
    codes = [*factor_codes, *axial_codes, *((0.0, 0.0, 0.0, 0.0) for _ in range(center_points))]

    rows = []
    for index, code in enumerate(codes, start=1):
        values = {**FIXED_FACTORS, **decode(code)}
        rows.append({"configuration_id": f"refine-{index:03d}", **values})
    return pd.DataFrame(rows, columns=["configuration_id", *DOE_FACTOR_COLUMNS])


def main() -> None:
    args = parse_args()
    design = generate_design(args.center_points)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    design.to_csv(args.output, index=False)
    print(f"Wrote {len(design)} central-composite configurations to {args.output}")


if __name__ == "__main__":
    main()
