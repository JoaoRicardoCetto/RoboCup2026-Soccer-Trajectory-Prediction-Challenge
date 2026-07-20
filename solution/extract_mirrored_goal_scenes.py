from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.validation_split import build_split_report, extract_validation_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract goal_r match segments and mirror them into additional "
            "goal_l-equivalent training scenes."
        )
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
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenes = extract_validation_split(
        args.source,
        args.output,
        recursive=args.recursive,
        max_files=args.max_files,
        goal_playmode="goal_r",
        mirror=True,
        filename_suffix="_mirrored",
    )

    report = build_split_report(args.source, args.output, scenes)
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
