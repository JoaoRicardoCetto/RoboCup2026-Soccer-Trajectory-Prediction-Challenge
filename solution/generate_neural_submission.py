from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from stp_baseline.config import get_profile, profile_names
from stp_baseline.neural_residual import (
    build_residual_dataset,
    generate_base_predictions,
    generate_heuristic_predictions,
    load_model,
    residuals_to_frames,
    write_prediction_frames,
)
from stp_baseline.templates import template_feature_modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a residual-MLP submission on top of the template baseline."
    )
    parser.add_argument("--input", type=Path, required=True, help="Target input directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument("--model", type=Path, required=True, help="Trained .npz model path.")
    parser.add_argument("--template-input", type=Path, required=True, help="Template input directory.")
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
        help="Base heuristic profile used before template blending.",
    )
    parser.add_argument("--template-weight", type=float, default=0.80)
    parser.add_argument("--template-count", type=int, default=15)
    parser.add_argument("--ball-template-weight", type=float, default=0.75)
    parser.add_argument("--player-template-weight", type=float, default=0.80)
    parser.add_argument(
        "--template-feature-mode",
        choices=template_feature_modes(),
        default="position",
        help="Feature set used to retrieve nearest templates.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        help="Override residual blend strength stored in the model.",
    )
    parser.add_argument(
        "--allow-self-template",
        action="store_true",
        help="Allow a target file to use a same-named template. Use only for debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, history_frames, stored_alpha, metadata = load_model(args.model)
    alpha = stored_alpha if args.alpha is None else args.alpha
    target_columns = metadata["target_columns"].split(",")

    with TemporaryDirectory() as temp_dir:
        base_dir = Path(temp_dir) / "base"
        heuristic_dir = Path(temp_dir) / "heuristic"
        config = get_profile(args.profile)
        generate_base_predictions(
            input_dir=args.input,
            template_input_dir=args.template_input,
            template_gt_dir=args.template_gt,
            output_dir=base_dir,
            config=config,
            template_weight=args.template_weight,
            template_count=args.template_count,
            ball_template_weight=args.ball_template_weight,
            player_template_weight=args.player_template_weight,
            template_feature_mode=args.template_feature_mode,
            leave_one_out=not args.allow_self_template,
        )
        residual_feature_mode = metadata.get("residual_feature_mode", "standard")
        if residual_feature_mode != "standard":
            generate_heuristic_predictions(args.input, heuristic_dir, config)
        dataset = build_residual_dataset(
            input_dir=args.input,
            base_dir=base_dir,
            gt_dir=None,
            history_frames=history_frames,
            target_columns=target_columns,
            feature_mode=residual_feature_mode,
            heuristic_dir=heuristic_dir if residual_feature_mode != "standard" else None,
        )
        predicted_residuals = model.predict(dataset.features)
        output_frames = residuals_to_frames(
            dataset,
            predicted_residuals,
            alpha,
            target_columns=target_columns,
        )
        write_prediction_frames(output_frames, args.output)


if __name__ == "__main__":
    main()
