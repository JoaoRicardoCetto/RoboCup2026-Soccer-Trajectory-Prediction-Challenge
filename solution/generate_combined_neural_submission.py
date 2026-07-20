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
        description="Generate a submission with a primary residual model and an override model."
    )
    parser.add_argument("--input", type=Path, required=True, help="Target input directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument(
        "--primary-model",
        type=Path,
        required=True,
        help="Residual model used for the full trajectory.",
    )
    parser.add_argument(
        "--override-model",
        type=Path,
        required=True,
        help="Residual model whose target columns overwrite the primary output.",
    )
    parser.add_argument("--template-input", type=Path, required=True, help="Template input directory.")
    parser.add_argument("--template-gt", type=Path, required=True, help="Template ground-truth directory.")
    parser.add_argument(
        "--profile",
        choices=profile_names(),
        default="local_validation_tuned",
        help="Base heuristic profile used before template blending.",
    )
    parser.add_argument("--template-weight", type=float, default=0.78)
    parser.add_argument("--template-count", type=int, default=10)
    parser.add_argument("--ball-template-weight", type=float, default=0.75)
    parser.add_argument("--player-template-weight", type=float, default=0.78)
    parser.add_argument(
        "--template-feature-mode",
        choices=template_feature_modes(),
        default="ball_motion",
        help="Feature set used to retrieve nearest templates.",
    )
    parser.add_argument("--primary-alpha", type=float, help="Override primary model alpha.")
    parser.add_argument("--override-alpha", type=float, help="Override override-model alpha.")
    parser.add_argument(
        "--override-base",
        choices=("template", "primary"),
        default="primary",
        help="Base predictions used by the override model.",
    )
    parser.add_argument(
        "--allow-self-template",
        action="store_true",
        help="Allow a target file to use a same-named template. Use only for debugging.",
    )
    return parser.parse_args()


def apply_model(
    input_dir: Path,
    base_dir: Path,
    heuristic_dir: Path | None,
    model_path: Path,
    alpha_override: float | None,
) -> tuple[dict[str, object], list[str]]:
    model, history_frames, stored_alpha, metadata = load_model(model_path)
    target_columns = metadata["target_columns"].split(",")
    residual_feature_mode = metadata.get("residual_feature_mode", "standard")
    alpha = stored_alpha if alpha_override is None else alpha_override
    dataset = build_residual_dataset(
        input_dir=input_dir,
        base_dir=base_dir,
        gt_dir=None,
        history_frames=history_frames,
        target_columns=target_columns,
        feature_mode=residual_feature_mode,
        heuristic_dir=heuristic_dir if residual_feature_mode != "standard" else None,
    )
    predicted_residuals = model.predict(dataset.features)
    return (
        residuals_to_frames(
            dataset,
            predicted_residuals,
            alpha,
            target_columns=target_columns,
        ),
        target_columns,
    )


def main() -> None:
    args = parse_args()
    primary_metadata = load_model(args.primary_model)[3]
    override_metadata = load_model(args.override_model)[3]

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
        if (
            primary_metadata.get("residual_feature_mode", "standard") != "standard"
            or override_metadata.get("residual_feature_mode", "standard") != "standard"
        ):
            generate_heuristic_predictions(args.input, heuristic_dir, config)

        primary_frames, _ = apply_model(
            input_dir=args.input,
            base_dir=base_dir,
            heuristic_dir=heuristic_dir,
            model_path=args.primary_model,
            alpha_override=args.primary_alpha,
        )

        override_base_dir = base_dir
        if args.override_base == "primary":
            override_base_dir = Path(temp_dir) / "primary"
            write_prediction_frames(primary_frames, override_base_dir)

        override_frames, override_columns = apply_model(
            input_dir=args.input,
            base_dir=override_base_dir,
            heuristic_dir=heuristic_dir,
            model_path=args.override_model,
            alpha_override=args.override_alpha,
        )

        for name, frame in primary_frames.items():
            for column in override_columns:
                frame[column] = override_frames[name][column]

        write_prediction_frames(primary_frames, args.output)


if __name__ == "__main__":
    main()
