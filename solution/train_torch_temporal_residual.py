from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stp_baseline.constants import PREDICT_FRAMES
from stp_baseline.config import get_profile, profile_names
from stp_baseline.neural_residual import generate_base_predictions
from stp_baseline.schema import evaluated_columns
from stp_baseline.templates import template_feature_modes
from stp_baseline.torch_temporal import (
    PyTorchRequiredError,
    build_temporal_dataset,
    build_temporal_report,
    evaluate_temporal_predictions,
    import_torch,
    predict_temporal_residuals,
    save_temporal_checkpoint,
    train_temporal_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch GRU residual model on top of the template baseline."
    )
    parser.add_argument("--train-input", type=Path, required=True, help="Training input directory.")
    parser.add_argument("--train-gt", type=Path, required=True, help="Training ground-truth directory.")
    parser.add_argument("--train-base", type=Path, help="Optional precomputed training base directory.")
    parser.add_argument(
        "--validation-input",
        type=Path,
        required=True,
        help="Validation input directory.",
    )
    parser.add_argument(
        "--validation-gt",
        type=Path,
        required=True,
        help="Validation ground-truth directory.",
    )
    parser.add_argument(
        "--validation-base",
        type=Path,
        help="Optional precomputed validation base directory.",
    )
    parser.add_argument("--model-output", type=Path, required=True, help="Output .pt checkpoint path.")
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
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
    parser.add_argument("--history-frames", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument(
        "--model-kind",
        choices=("gru", "transformer", "tcn"),
        default="gru",
        help="Temporal model architecture.",
    )
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--endpoint-weight", type=float, default=0.10)
    parser.add_argument("--mse-weight", type=float, default=0.02)
    parser.add_argument(
        "--frame-weight-ranges",
        default="",
        help=(
            "Optional comma-separated 1-based frame ranges and weights, "
            "for example 11-20:2.0,21-30:1.10."
        ),
    )
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, or cuda:0.")
    parser.add_argument(
        "--target-columns",
        nargs="+",
        default=evaluated_columns(),
        help="Residual output columns to train, for example b_x b_y.",
    )
    parser.add_argument(
        "--alphas",
        default="0,0.50,0.70,0.85,0.90,0.95,1.00,1.05,1.10",
        help="Comma-separated residual blend strengths to validate.",
    )
    return parser.parse_args()


def parse_alphas(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def parse_frame_weight_ranges(raw: str) -> list[float] | None:
    if not raw.strip():
        return None
    weights = [1.0] * PREDICT_FRAMES
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid frame weight range: {item}")
        frame_range, value = item.split(":", 1)
        weight = float(value)
        if weight <= 0:
            raise ValueError(f"Frame weight must be positive: {item}")
        if "-" in frame_range:
            start_text, end_text = frame_range.split("-", 1)
            start = int(start_text)
            end = int(end_text)
        else:
            start = end = int(frame_range)
        if start < 1 or end > PREDICT_FRAMES or start > end:
            raise ValueError(f"Frame range out of bounds: {item}")
        for frame in range(start - 1, end):
            weights[frame] = weight
    return weights


def format_frame_weights(weights: list[float] | None) -> str:
    if weights is None:
        return ""
    return ",".join(f"{weight:.6g}" for weight in weights)


def main() -> None:
    args = parse_args()
    import_torch()
    config = get_profile(args.profile)
    frame_weights = parse_frame_weight_ranges(args.frame_weight_ranges)

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        train_base_dir = args.train_base or temp_path / "train-base"
        validation_base_dir = args.validation_base or temp_path / "validation-base"

        if args.train_base is None:
            generate_base_predictions(
                input_dir=args.train_input,
                template_input_dir=args.train_input,
                template_gt_dir=args.train_gt,
                output_dir=train_base_dir,
                config=config,
                template_weight=args.template_weight,
                template_count=args.template_count,
                ball_template_weight=args.ball_template_weight,
                player_template_weight=args.player_template_weight,
                template_feature_mode=args.template_feature_mode,
                leave_one_out=True,
            )
        if args.validation_base is None:
            generate_base_predictions(
                input_dir=args.validation_input,
                template_input_dir=args.train_input,
                template_gt_dir=args.train_gt,
                output_dir=validation_base_dir,
                config=config,
                template_weight=args.template_weight,
                template_count=args.template_count,
                ball_template_weight=args.ball_template_weight,
                player_template_weight=args.player_template_weight,
                template_feature_mode=args.template_feature_mode,
                leave_one_out=True,
            )

        train_dataset = build_temporal_dataset(
            input_dir=args.train_input,
            base_dir=train_base_dir,
            gt_dir=args.train_gt,
            history_frames=args.history_frames,
            target_columns=args.target_columns,
        )
        validation_dataset = build_temporal_dataset(
            input_dir=args.validation_input,
            base_dir=validation_base_dir,
            gt_dir=args.validation_gt,
            history_frames=args.history_frames,
            target_columns=args.target_columns,
        )

        model, history, device_name = train_temporal_model(
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            hidden_size=args.hidden_size,
            dropout=args.dropout,
            model_kind=args.model_kind,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            endpoint_weight=args.endpoint_weight,
            mse_weight=args.mse_weight,
            frame_weights=None if frame_weights is None else np.array(frame_weights),
            patience=args.patience,
            seed=args.seed,
            device_name=args.device,
        )

        predicted_validation_residuals = predict_temporal_residuals(
            model,
            validation_dataset,
            device_name,
        )
        evaluations = evaluate_temporal_predictions(
            validation_dataset,
            predicted_validation_residuals,
            args.validation_gt,
            parse_alphas(args.alphas),
        )
        best = evaluations[0]
        baseline = next(
            evaluation for alpha, evaluation in evaluations if abs(alpha) < 1e-9
        ).overall_average_error

        save_temporal_checkpoint(
            path=args.model_output,
            model=model,
            history_frames=args.history_frames,
            hidden_size=args.hidden_size,
            dropout=args.dropout,
            model_kind=args.model_kind,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            alpha=best[0],
            history_columns=train_dataset.history_columns,
            target_columns=args.target_columns,
            device_name=device_name,
            metadata={
                "base_kind": "precomputed" if args.train_base or args.validation_base else "generated",
                "template_weight": f"{args.template_weight}",
                "template_count": f"{args.template_count}",
                "ball_template_weight": f"{args.ball_template_weight}",
                "player_template_weight": f"{args.player_template_weight}",
                "template_feature_mode": args.template_feature_mode,
                "model_kind": args.model_kind,
                "num_layers": f"{args.num_layers}",
                "num_heads": f"{args.num_heads}",
                "target_columns": ",".join(args.target_columns),
                "endpoint_weight": f"{args.endpoint_weight}",
                "mse_weight": f"{args.mse_weight}",
                "frame_weights": format_frame_weights(frame_weights),
                "validation_error": f"{best[1].overall_average_error:.6f}",
            },
        )

        report = build_temporal_report(
            baseline_error=baseline,
            history=history,
            results=evaluations,
            model_path=args.model_output,
            device_name=device_name,
        )
        print(report)

        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (PyTorchRequiredError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
