from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from stp_baseline.config import get_profile, profile_names
from stp_baseline.neural_residual import generate_base_predictions
from stp_baseline.templates import template_feature_modes
from stp_baseline.torch_object_transformer import (
    PyTorchRequiredError,
    build_object_transformer_dataset,
    build_object_transformer_report,
    evaluate_object_transformer_predictions,
    import_torch,
    predict_object_transformer_residuals,
    save_object_transformer_checkpoint,
    train_object_transformer_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch object-token Transformer residual model."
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
    parser.add_argument(
        "--train-base",
        type=Path,
        help="Optional precomputed base prediction directory for training.",
    )
    parser.add_argument(
        "--validation-base",
        type=Path,
        help="Optional precomputed base prediction directory for validation.",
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
    parser.add_argument("--history-frames", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=160)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=0.15,
        help="Maximum normalized residual amplitude produced by the model.",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument(
        "--endpoint-weight",
        type=float,
        default=0.15,
        help="Extra loss weight for the final predicted frame.",
    )
    parser.add_argument(
        "--residual-weight",
        type=float,
        default=0.0001,
        help="Small regularization weight on predicted normalized residuals.",
    )
    parser.add_argument(
        "--ball-loss-weight",
        type=float,
        default=1.0,
        help="Training loss weight for the ball object.",
    )
    parser.add_argument(
        "--player-loss-weight",
        type=float,
        default=1.0,
        help="Training loss weight for each evaluated left-side player.",
    )
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, or cuda:0.")
    parser.add_argument(
        "--alphas",
        default="0,0.25,0.40,0.50,0.60,0.70,0.80,0.90,1.00,1.10",
        help="Comma-separated residual blend strengths to validate.",
    )
    return parser.parse_args()


def parse_alphas(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def copy_or_generate_base(
    *,
    provided_base: Path | None,
    output_base: Path,
    input_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    args: argparse.Namespace,
) -> Path:
    if provided_base is not None:
        return provided_base

    generate_base_predictions(
        input_dir=input_dir,
        template_input_dir=template_input_dir,
        template_gt_dir=template_gt_dir,
        output_dir=output_base,
        config=get_profile(args.profile),
        template_weight=args.template_weight,
        template_count=args.template_count,
        ball_template_weight=args.ball_template_weight,
        player_template_weight=args.player_template_weight,
        template_feature_mode=args.template_feature_mode,
        leave_one_out=True,
    )
    return output_base


def main() -> None:
    args = parse_args()
    import_torch()

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        train_base_dir = copy_or_generate_base(
            provided_base=args.train_base,
            output_base=temp_path / "train-base",
            input_dir=args.train_input,
            template_input_dir=args.train_input,
            template_gt_dir=args.train_gt,
            args=args,
        )
        validation_base_dir = copy_or_generate_base(
            provided_base=args.validation_base,
            output_base=temp_path / "validation-base",
            input_dir=args.validation_input,
            template_input_dir=args.train_input,
            template_gt_dir=args.train_gt,
            args=args,
        )

        train_dataset = build_object_transformer_dataset(
            input_dir=args.train_input,
            base_dir=train_base_dir,
            gt_dir=args.train_gt,
            history_frames=args.history_frames,
        )
        validation_dataset = build_object_transformer_dataset(
            input_dir=args.validation_input,
            base_dir=validation_base_dir,
            gt_dir=args.validation_gt,
            history_frames=args.history_frames,
        )

        model, history, device_name = train_object_transformer_model(
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
            residual_scale=args.residual_scale,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            endpoint_weight=args.endpoint_weight,
            residual_weight=args.residual_weight,
            ball_loss_weight=args.ball_loss_weight,
            player_loss_weight=args.player_loss_weight,
            patience=args.patience,
            seed=args.seed,
            device_name=args.device,
        )

        predicted_validation_residuals = predict_object_transformer_residuals(
            model,
            validation_dataset,
            device_name,
            batch_size=args.batch_size,
        )
        evaluations = evaluate_object_transformer_predictions(
            validation_dataset,
            predicted_validation_residuals,
            args.validation_gt,
            parse_alphas(args.alphas),
        )
        best = evaluations[0]
        baseline = next(
            evaluation for alpha, evaluation in evaluations if abs(alpha) < 1e-9
        ).overall_average_error

        save_object_transformer_checkpoint(
            path=args.model_output,
            model=model,
            history_frames=args.history_frames,
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
            residual_scale=args.residual_scale,
            alpha=best[0],
            device_name=device_name,
            metadata={
                "template_weight": f"{args.template_weight}",
                "template_count": f"{args.template_count}",
                "ball_template_weight": f"{args.ball_template_weight}",
                "player_template_weight": f"{args.player_template_weight}",
                "template_feature_mode": args.template_feature_mode,
                "endpoint_weight": f"{args.endpoint_weight}",
                "residual_weight": f"{args.residual_weight}",
                "ball_loss_weight": f"{args.ball_loss_weight}",
                "player_loss_weight": f"{args.player_loss_weight}",
                "residual_scale": f"{args.residual_scale}",
                "validation_error": f"{best[1].overall_average_error:.6f}",
            },
        )

        report = build_object_transformer_report(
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

        if args.train_base is None and (temp_path / "train-base").exists():
            shutil.rmtree(temp_path / "train-base", ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except PyTorchRequiredError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
