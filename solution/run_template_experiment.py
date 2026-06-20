from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.config import get_profile, profile_names
from stp_baseline.templates import (
    build_template_report,
    evaluate_template_blend,
    template_feature_modes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a nearest-template blend against a local ground-truth split."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input test-data directory.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth directory.")
    parser.add_argument(
        "--profile",
        choices=profile_names(),
        default="local_validation_tuned",
        help="Base heuristic profile.",
    )
    parser.add_argument(
        "--weights",
        default="0,0.1,0.25,0.5,0.75,1.0",
        help="Comma-separated template blend weights.",
    )
    parser.add_argument(
        "--use-self",
        action="store_true",
        help="Allow a scene to use itself as a template. This is only useful for debugging overfit.",
    )
    parser.add_argument(
        "--template-count",
        type=int,
        default=1,
        help="Number of nearest templates to average.",
    )
    parser.add_argument(
        "--template-feature-mode",
        choices=template_feature_modes(),
        default="position",
        help="Feature set used to retrieve nearest templates.",
    )
    parser.add_argument("--output", type=Path, help="Optional markdown report path.")
    return parser.parse_args()


def parse_weights(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def main() -> None:
    args = parse_args()
    results = evaluate_template_blend(
        input_dir=args.input,
        gt_dir=args.gt,
        config=get_profile(args.profile),
        template_weights=parse_weights(args.weights),
        template_count=args.template_count,
        template_feature_mode=args.template_feature_mode,
        leave_one_out=not args.use_self,
    )
    report = build_template_report(
        args.input,
        args.gt,
        results,
        leave_one_out=not args.use_self,
        template_count=args.template_count,
        template_feature_mode=args.template_feature_mode,
    )
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
