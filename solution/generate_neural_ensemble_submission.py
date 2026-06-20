from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stp_baseline.config import get_profile, profile_names
from stp_baseline.neural_residual import (
    build_residual_dataset,
    generate_base_predictions,
    generate_heuristic_predictions,
    load_model,
    residuals_to_frames,
    write_prediction_frames,
)
from stp_baseline.schema import evaluated_columns
from stp_baseline.templates import template_feature_modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a submission by averaging multiple residual MLP models."
    )
    parser.add_argument("--input", type=Path, required=True, help="Target input directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument(
        "--models",
        type=Path,
        nargs="+",
        required=True,
        help="Trained .npz residual model paths.",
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
    parser.add_argument(
        "--alpha",
        type=float,
        help="Override residual blend strength for every model.",
    )
    parser.add_argument(
        "--allow-self-template",
        action="store_true",
        help="Allow a target file to use a same-named template. Use only for debugging.",
    )
    return parser.parse_args()


def generate_model_frames(
    input_dir: Path,
    base_dir: Path,
    heuristic_dir: Path | None,
    model_path: Path,
    alpha_override: float | None,
) -> dict[str, pd.DataFrame]:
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
    predictions = model.predict(dataset.features)
    return residuals_to_frames(
        dataset,
        predictions,
        alpha,
        target_columns=target_columns,
    )


def average_model_frames(model_frames: list[dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    if not model_frames:
        raise ValueError("At least one model prediction set is required.")

    columns = evaluated_columns()
    names = sorted(model_frames[0])
    averaged: dict[str, pd.DataFrame] = {}
    for name in names:
        output_df = model_frames[0][name].copy()
        for column in columns:
            stacked = np.vstack(
                [frames_by_name[name][column].to_numpy(dtype=float) for frames_by_name in model_frames]
            )
            output_df[column] = np.round(np.mean(stacked, axis=0), 4)
        averaged[name] = output_df
    return averaged


def main() -> None:
    args = parse_args()
    model_metadata = [load_model(model_path)[3] for model_path in args.models]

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
        if any(
            metadata.get("residual_feature_mode", "standard") != "standard"
            for metadata in model_metadata
        ):
            generate_heuristic_predictions(args.input, heuristic_dir, config)
        model_frames = [
            generate_model_frames(args.input, base_dir, heuristic_dir, model_path, args.alpha)
            for model_path in args.models
        ]
        write_prediction_frames(average_model_frames(model_frames), args.output)


if __name__ == "__main__":
    main()
