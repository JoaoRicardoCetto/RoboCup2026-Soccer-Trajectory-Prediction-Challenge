from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.experiments import (
    build_experiment_report,
    curated_experiment_configs,
    rank_configs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run curated heuristic experiments against a ground-truth split."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input test-data directory.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth directory.")
    parser.add_argument("--output", type=Path, help="Optional markdown report path.")
    parser.add_argument("--top", type=int, default=10, help="Number of ranked rows to report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = curated_experiment_configs()
    ranked_results = rank_configs(args.input, args.gt, configs)
    report = build_experiment_report(args.input, args.gt, ranked_results, args.top)

    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
