"""Select the best three-level DoE configurations for extended seed confirmation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from stp_baseline.doe import DOE_FACTOR_COLUMNS


def select_top_configurations(summary: pd.DataFrame, top_configurations: int) -> pd.DataFrame:
    required = ["configuration_id", *DOE_FACTOR_COLUMNS, "mean_validation_error"]
    missing = [column for column in required if column not in summary.columns]
    if missing:
        raise ValueError(f"Input summary is missing columns: {missing}")
    if top_configurations < 1:
        raise ValueError("top_configurations must be positive.")

    return (
        summary.sort_values(["mean_validation_error", "configuration_id"], kind="stable")
        .head(top_configurations)
        .loc[:, ["configuration_id", *DOE_FACTOR_COLUMNS]]
        .copy()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an extended-seed confirmation design.")
    parser.add_argument("--summary", type=Path, required=True, help="Screening configuration_summary.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Output confirmation design.csv.")
    parser.add_argument("--top-configurations", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    design = select_top_configurations(pd.read_csv(args.summary), args.top_configurations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    design.to_csv(args.output, index=False)
    print(f"Wrote {len(design)} confirmation configurations to {args.output}")


if __name__ == "__main__":
    main()
