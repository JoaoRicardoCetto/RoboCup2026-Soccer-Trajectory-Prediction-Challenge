from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from stp_baseline.config import get_profile, profile_names
from stp_baseline.schema import evaluated_columns
from stp_baseline.neural_residual import (
    build_neural_report,
    build_residual_dataset,
    evaluate_neural_predictions,
    generate_base_predictions,
    generate_heuristic_predictions,
    residual_feature_modes,
    save_model,
    train_residual_mlp,
)
from stp_baseline.templates import template_feature_modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a NumPy residual MLP on top of the template baseline."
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
    parser.add_argument("--model-output", type=Path, required=True, help="Output .npz model path.")
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
    parser.add_argument(
        "--template-input",
        type=Path,
        help=(
            "Optional separate template-retrieval pool input directory. Defaults to "
            "--train-input so the residual-MLP training rows and the nearest-neighbor "
            "template pool can be sized independently, for example when augmenting "
            "training rows with mirrored scenes without also enlarging the template pool."
        ),
    )
    parser.add_argument(
        "--template-gt",
        type=Path,
        help="Optional separate template-retrieval pool ground-truth directory. Defaults to --train-gt.",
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
    parser.add_argument("--history-frames", type=int, default=6)
    parser.add_argument(
        "--residual-feature-mode",
        choices=residual_feature_modes(),
        default="standard",
        help="Feature set used by the residual model.",
    )
    parser.add_argument(
        "--target-columns",
        nargs="+",
        default=evaluated_columns(),
        help="Residual output columns to train, for example b_x b_y.",
    )
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument(
        "--patience",
        type=int,
        help="Optional early-stopping patience measured in epochs without validation-loss improvement.",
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
    config = get_profile(args.profile)
    template_input_dir = args.template_input if args.template_input is not None else args.train_input
    template_gt_dir = args.template_gt if args.template_gt is not None else args.train_gt

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        train_base_dir = temp_path / "train-base"
        validation_base_dir = temp_path / "validation-base"
        train_heuristic_dir = temp_path / "train-heuristic"
        validation_heuristic_dir = temp_path / "validation-heuristic"

        generate_base_predictions(
            input_dir=args.train_input,
            template_input_dir=template_input_dir,
            template_gt_dir=template_gt_dir,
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
            template_input_dir=template_input_dir,
            template_gt_dir=template_gt_dir,
            output_dir=validation_base_dir,
            config=config,
            template_weight=args.template_weight,
            template_count=args.template_count,
            ball_template_weight=args.ball_template_weight,
            player_template_weight=args.player_template_weight,
            template_feature_mode=args.template_feature_mode,
            leave_one_out=True,
        )
        if args.residual_feature_mode != "standard":
            generate_heuristic_predictions(args.train_input, train_heuristic_dir, config)
            generate_heuristic_predictions(args.validation_input, validation_heuristic_dir, config)

        train_dataset = build_residual_dataset(
            input_dir=args.train_input,
            base_dir=train_base_dir,
            gt_dir=args.train_gt,
            history_frames=args.history_frames,
            target_columns=args.target_columns,
            feature_mode=args.residual_feature_mode,
            heuristic_dir=train_heuristic_dir if args.residual_feature_mode != "standard" else None,
        )
        validation_dataset = build_residual_dataset(
            input_dir=args.validation_input,
            base_dir=validation_base_dir,
            gt_dir=args.validation_gt,
            history_frames=args.history_frames,
            target_columns=args.target_columns,
            feature_mode=args.residual_feature_mode,
            heuristic_dir=validation_heuristic_dir
            if args.residual_feature_mode != "standard"
            else None,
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
                "template_weight": f"{args.template_weight}",
                "template_count": f"{args.template_count}",
                "ball_template_weight": f"{args.ball_template_weight}",
                "player_template_weight": f"{args.player_template_weight}",
                "template_feature_mode": args.template_feature_mode,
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
