from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.evaluation import (
    build_markdown_report,
    evaluate_submission,
    validate_submission,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a submission and optionally evaluate it against ground truth."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input test-data directory.")
    parser.add_argument("--submit", type=Path, required=True, help="Submission directory.")
    parser.add_argument("--gt", type=Path, help="Optional ground-truth directory.")
    parser.add_argument("--output", type=Path, help="Optional markdown report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validation = validate_submission(args.input, args.submit)
    evaluation = evaluate_submission(args.gt, args.submit) if args.gt else None
    report = build_markdown_report(args.input, args.submit, validation, evaluation)

    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
