from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.config import get_profile, profile_names
from stp_baseline.templates import (
    build_template_library_report,
    evaluate_template_blend_from_library,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate template blending with a separate template library."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Validation input directory.",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        required=True,
        help="Validation ground-truth directory.",
    )
    parser.add_argument(
        "--template-input",
        type=Path,
        required=True,
        help="Template library input directory.",
    )
    parser.add_argument(
        "--template-gt",
        type=Path,
        required=True,
        help="Template library ground-truth directory.",
    )
    parser.add_argument(
        "--profile",
        choices=profile_names(),
        default="local_validation_tuned",
        help="Heuristic profile to blend with templates.",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=[0.0, 0.10, 0.25, 0.40, 0.50, 0.65, 0.75, 1.0],
        help="Template weights to evaluate.",
    )
    parser.add_argument(
        "--template-count",
        type=int,
        default=1,
        help="Number of nearest templates to average.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional markdown report path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_template_blend_from_library(
        input_dir=args.input,
        gt_dir=args.gt,
        template_input_dir=args.template_input,
        template_gt_dir=args.template_gt,
        config=get_profile(args.profile),
        template_weights=args.weights,
        template_count=args.template_count,
    )
    report = build_template_library_report(
        input_dir=args.input,
        gt_dir=args.gt,
        template_input_dir=args.template_input,
        template_gt_dir=args.template_gt,
        results=results,
        template_count=args.template_count,
    )
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
