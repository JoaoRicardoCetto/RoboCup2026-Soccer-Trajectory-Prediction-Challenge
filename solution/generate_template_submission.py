from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.config import get_profile, profile_names
from stp_baseline.templates import generate_template_blend_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a submission by blending heuristic predictions with a template library."
    )
    parser.add_argument("--input", type=Path, required=True, help="Target input directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument(
        "--template-input",
        type=Path,
        required=True,
        help="Template input directory.",
    )
    parser.add_argument(
        "--template-gt",
        type=Path,
        required=True,
        help="Template ground-truth directory.",
    )
    parser.add_argument(
        "--profile",
        choices=profile_names(),
        default="local_validation_tuned",
        help="Base heuristic profile.",
    )
    parser.add_argument(
        "--template-weight",
        type=float,
        default=0.25,
        help="Blend weight for nearest-template displacement prediction.",
    )
    parser.add_argument(
        "--template-count",
        type=int,
        default=1,
        help="Number of nearest templates to average.",
    )
    parser.add_argument(
        "--allow-self-template",
        action="store_true",
        help="Allow a target file to use a same-named template. Use only for debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_template_blend_submission(
        input_dir=args.input,
        template_input_dir=args.template_input,
        template_gt_dir=args.template_gt,
        output_dir=args.output,
        config=get_profile(args.profile),
        template_weight=args.template_weight,
        template_count=args.template_count,
        leave_one_out=not args.allow_self_template,
    )


if __name__ == "__main__":
    main()
