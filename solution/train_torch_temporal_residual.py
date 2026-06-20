from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from stp_baseline.config import get_profile, profile_names
from stp_baseline.neural_residual import generate_base_predictions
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
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, or cuda:0.")
    parser.add_argument(
        "--alphas",
        default="0,0.50,0.70,0.85,0.90,0.95,1.00,1.05,1.10",
        help="Comma-separated residual blend strengths to validate.",
    )
    return parser.parse_args()


def parse_alphas(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def main() -> None:
    args = parse_args()
    import_torch()
    config = get_profile(args.profile)

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        train_base_dir = temp_path / "train-base"
        validation_base_dir = temp_path / "validation-base"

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
        )
        validation_dataset = build_temporal_dataset(
            input_dir=args.validation_input,
            base_dir=validation_base_dir,
            gt_dir=args.validation_gt,
            history_frames=args.history_frames,
        )

        model, history, device_name = train_temporal_model(
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            hidden_size=args.hidden_size,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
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
            alpha=best[0],
            device_name=device_name,
            metadata={
                "template_weight": f"{args.template_weight}",
                "template_count": f"{args.template_count}",
                "ball_template_weight": f"{args.ball_template_weight}",
                "player_template_weight": f"{args.player_template_weight}",
                "template_feature_mode": args.template_feature_mode,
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
    except PyTorchRequiredError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
