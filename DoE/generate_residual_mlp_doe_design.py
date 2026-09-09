"""Generate the full two-level factorial design used by the residual MLP DoE."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from stp_baseline.doe import DOE_FACTOR_COLUMNS, generate_full_factorial_design


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the 2^10 residual MLP full-factorial DoE design.")
    parser.add_argument("--output", type=Path, required=True, help="Output design.csv path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    design = generate_full_factorial_design()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    design.to_csv(args.output, index=False)
    print(f"Wrote {len(design)} configurations to {args.output}")
    print(f"Factors: {', '.join(DOE_FACTOR_COLUMNS)}")


if __name__ == "__main__":
    main()
