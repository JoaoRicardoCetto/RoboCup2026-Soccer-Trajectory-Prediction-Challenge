from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.dataset_split import build_dataset_split_report, split_scene_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split extracted STP scenes into train and validation directories."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory containing input/ and ground-truth/ scene subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory that will receive train/ and validation/ subdirectories.",
    )
    parser.add_argument(
        "--validation-stride",
        type=int,
        default=5,
        help="Send every Nth scene to validation.",
    )
    parser.add_argument(
        "--validation-offset",
        type=int,
        default=0,
        help="Offset used with --validation-stride.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = split_scene_dataset(
        source_dir=args.source,
        output_dir=args.output,
        validation_stride=args.validation_stride,
        validation_offset=args.validation_offset,
    )
    report = build_dataset_split_report(args.source, args.output, summary)
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
