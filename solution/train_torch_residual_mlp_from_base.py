from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stp_baseline.neural_residual import (
    build_residual_dataset,
    evaluate_neural_predictions,
    residual_feature_modes,
)
from stp_baseline.schema import evaluated_columns
from stp_baseline.torch_residual_mlp import (
    PyTorchRequiredError,
    build_torch_residual_report,
    import_torch,
    predict_torch_residual_mlp,
    save_torch_residual_mlp_checkpoint,
    train_torch_residual_mlp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch deep residual MLP against precomputed base predictions."
    )
    parser.add_argument("--train-input", type=Path, required=True, help="Training input directory.")
    parser.add_argument("--train-base", type=Path, required=True, help="Training base prediction directory.")
    parser.add_argument("--train-gt", type=Path, required=True, help="Training ground-truth directory.")
    parser.add_argument("--validation-input", type=Path, required=True, help="Validation input directory.")
    parser.add_argument("--validation-base", type=Path, required=True, help="Validation base prediction directory.")
    parser.add_argument("--validation-gt", type=Path, required=True, help="Validation ground-truth directory.")
    parser.add_argument("--model-output", type=Path, required=True, help="Output .pt checkpoint path.")
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
    parser.add_argument("--train-heuristic", type=Path, help="Training heuristic prediction directory.")
    parser.add_argument("--validation-heuristic", type=Path, help="Validation heuristic prediction directory.")
    parser.add_argument(
        "--residual-feature-mode",
        choices=residual_feature_modes(),
        default="ball_context",
        help="Feature set used by the residual model.",
    )
    parser.add_argument("--history-frames", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--residual-scale", type=float, default=0.18)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.0007)
    parser.add_argument("--weight-decay", type=float, default=0.0002)
    parser.add_argument("--endpoint-weight", type=float, default=0.10)
    parser.add_argument("--mse-weight", type=float, default=0.02)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, or cuda:0.")
    parser.add_argument(
        "--target-columns",
        nargs="+",
        default=evaluated_columns(),
        help="Residual output columns to train, for example b_x b_y.",
    )
    parser.add_argument(
        "--alphas",
        default="0,0.15,0.25,0.35,0.50,0.65,0.75,0.85,0.95,1.05",
        help="Comma-separated residual blend strengths to validate.",
    )
    return parser.parse_args()


def parse_alphas(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def main() -> None:
    args = parse_args()
    import_torch()
    if args.residual_feature_mode != "standard":
        if args.train_heuristic is None or args.validation_heuristic is None:
            raise ValueError(
                f"{args.residual_feature_mode} requires --train-heuristic and --validation-heuristic."
            )

    train_dataset = build_residual_dataset(
        input_dir=args.train_input,
        base_dir=args.train_base,
        gt_dir=args.train_gt,
        history_frames=args.history_frames,
        target_columns=args.target_columns,
        feature_mode=args.residual_feature_mode,
        heuristic_dir=args.train_heuristic,
    )
    validation_dataset = build_residual_dataset(
        input_dir=args.validation_input,
        base_dir=args.validation_base,
        gt_dir=args.validation_gt,
        history_frames=args.history_frames,
        target_columns=args.target_columns,
        feature_mode=args.residual_feature_mode,
        heuristic_dir=args.validation_heuristic,
    )

    model, history, state = train_torch_residual_mlp(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        residual_scale=args.residual_scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        endpoint_weight=args.endpoint_weight,
        mse_weight=args.mse_weight,
        patience=args.patience,
        seed=args.seed,
        device_name=args.device,
    )

    predicted_validation_residuals = predict_torch_residual_mlp(
        model,
        validation_dataset.features,
        state["input_mean"],
        state["input_std"],
        state["device"],
        batch_size=args.batch_size,
    )
    evaluations = evaluate_neural_predictions(
        validation_dataset,
        predicted_validation_residuals,
        args.validation_gt,
        parse_alphas(args.alphas),
        target_columns=args.target_columns,
    )
    best = evaluations[0]
    baseline = next(
        result for result in evaluations if abs(result.alpha) < 1e-9
    ).evaluation.overall_average_error

    save_torch_residual_mlp_checkpoint(
        path=args.model_output,
        model=model,
        input_mean=state["input_mean"],
        input_std=state["input_std"],
        history_frames=args.history_frames,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        residual_scale=args.residual_scale,
        alpha=best.alpha,
        target_columns=args.target_columns,
        metadata={
            "base_kind": "precomputed",
            "residual_feature_mode": args.residual_feature_mode,
            "target_columns": ",".join(args.target_columns),
            "endpoint_weight": f"{args.endpoint_weight}",
            "mse_weight": f"{args.mse_weight}",
            "validation_error": f"{best.evaluation.overall_average_error:.6f}",
        },
    )

    report = build_torch_residual_report(
        baseline_error=baseline,
        history=history,
        evaluations=evaluations,
        model_path=args.model_output,
        device_name=state["device"],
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

