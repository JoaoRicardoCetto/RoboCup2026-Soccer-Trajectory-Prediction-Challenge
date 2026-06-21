from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.neural_residual import (
    build_neural_report,
    build_residual_dataset,
    evaluate_neural_predictions,
    residual_feature_modes,
    save_model,
    train_residual_mlp,
)
from stp_baseline.schema import evaluated_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a residual MLP against precomputed base predictions."
    )
    parser.add_argument("--train-input", type=Path, required=True, help="Training input directory.")
    parser.add_argument("--train-base", type=Path, required=True, help="Training base prediction directory.")
    parser.add_argument("--train-gt", type=Path, required=True, help="Training ground-truth directory.")
    parser.add_argument("--validation-input", type=Path, required=True, help="Validation input directory.")
    parser.add_argument(
        "--validation-base",
        type=Path,
        required=True,
        help="Validation base prediction directory.",
    )
    parser.add_argument("--validation-gt", type=Path, required=True, help="Validation ground-truth directory.")
    parser.add_argument("--model-output", type=Path, required=True, help="Output .npz model path.")
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
    parser.add_argument(
        "--train-heuristic",
        type=Path,
        help="Optional training heuristic prediction directory required by context feature modes.",
    )
    parser.add_argument(
        "--validation-heuristic",
        type=Path,
        help="Optional validation heuristic prediction directory required by context feature modes.",
    )
    parser.add_argument(
        "--residual-feature-mode",
        choices=residual_feature_modes(),
        default="standard",
        help="Feature set used by the residual model.",
    )
    parser.add_argument("--history-frames", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument(
        "--patience",
        type=int,
        help="Optional early-stopping patience measured in epochs without validation-loss improvement.",
    )
    parser.add_argument(
        "--target-columns",
        nargs="+",
        default=evaluated_columns(),
        help="Residual output columns to train, for example b_x b_y.",
    )
    parser.add_argument(
        "--alphas",
        default="0,0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.75,1.0",
        help="Comma-separated residual blend strengths to validate.",
    )
    return parser.parse_args()


def parse_alphas(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def main() -> None:
    args = parse_args()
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

    model, history = train_residual_mlp(
        train_features=train_dataset.features,
        train_targets=train_dataset.residuals,
        validation_features=validation_dataset.features,
        validation_targets=validation_dataset.residuals,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        patience=args.patience,
    )

    predicted_validation_residuals = model.predict(validation_dataset.features)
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

    save_model(
        model=model,
        path=args.model_output,
        history_frames=args.history_frames,
        alpha=best.alpha,
        metadata={
            "base_kind": "precomputed",
            "residual_feature_mode": args.residual_feature_mode,
            "target_columns": ",".join(args.target_columns),
            "validation_error": f"{best.evaluation.overall_average_error:.6f}",
        },
        target_columns=args.target_columns,
    )

    report = build_neural_report(
        baseline_error=baseline,
        history=history,
        evaluations=evaluations,
        model_path=args.model_output,
    )
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
