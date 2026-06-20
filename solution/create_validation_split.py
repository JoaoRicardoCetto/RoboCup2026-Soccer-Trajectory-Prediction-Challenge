from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.validation_split import build_split_report, extract_validation_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract local STP validation scenes from full tracking data."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory containing full .tracking.csv and optional .event.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory. It will receive input/ and ground-truth/ subdirectories.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenes = extract_validation_split(args.source, args.output)
    report = build_split_report(args.source, args.output, scenes)
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
