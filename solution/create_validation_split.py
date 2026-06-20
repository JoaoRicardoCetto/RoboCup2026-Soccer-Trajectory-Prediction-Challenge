from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.validation_split import (
    build_split_report,
    extract_validation_split,
    extract_validation_split_from_zip,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract local STP validation scenes from full tracking data."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--source",
        type=Path,
        help="Directory containing full .tracking.csv and optional .event.csv files.",
    )
    source_group.add_argument(
        "--archive",
        type=Path,
        help="Zip archive containing full .tracking.csv and optional .event.csv files.",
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
    parser.add_argument(
        "--max-files",
        type=int,
        help="Optional maximum number of tracking files to read.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for tracking files when --source is a directory.",
    )
    parser.add_argument(
        "--compact-input",
        action="store_true",
        help="Write only the recent history window before the prediction target.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source is not None:
        scenes = extract_validation_split(
            args.source,
            args.output,
            recursive=args.recursive,
            max_files=args.max_files,
            keep_full_history=not args.compact_input,
        )
        source = args.source
    else:
        if args.archive is None:
            raise ValueError("Archive path is required when --source is not provided.")
        scenes = extract_validation_split_from_zip(
            args.archive,
            args.output,
            max_files=args.max_files,
            keep_full_history=not args.compact_input,
        )
        source = args.archive

    report = build_split_report(source, args.output, scenes)
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
