from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stp_baseline.constants import PREDICT_FRAMES
from stp_baseline.hyperparameter_grid import (
    GridSearchResult,
    TorchResidualMLPGridConfig,
    build_grid_report,
    expand_torch_residual_grid,
    rank_grid_results,
)
from stp_baseline.neural_residual import (
    build_residual_dataset,
    evaluate_neural_predictions,
    residual_feature_modes,
)
from stp_baseline.schema import evaluated_columns
from stp_baseline.torch_residual_mlp import (
    PyTorchRequiredError,
    import_torch,
    predict_torch_residual_mlp,
    save_torch_residual_mlp_checkpoint,
    train_torch_residual_mlp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid search for the PyTorch residual MLP using precomputed base predictions."
    )
    parser.add_argument("--train-input", type=Path, required=True, help="Training input directory.")
    parser.add_argument("--train-base", type=Path, required=True, help="Training base prediction directory.")
    parser.add_argument("--train-gt", type=Path, required=True, help="Training ground-truth directory.")
    parser.add_argument("--validation-input", type=Path, required=True, help="Validation input directory.")
    parser.add_argument("--validation-base", type=Path, required=True, help="Validation base prediction directory.")
    parser.add_argument("--validation-gt", type=Path, required=True, help="Validation ground-truth directory.")
    parser.add_argument("--train-heuristic", type=Path, help="Training heuristic prediction directory.")
    parser.add_argument("--validation-heuristic", type=Path, help="Validation heuristic prediction directory.")
    parser.add_argument(
        "--residual-feature-mode",
        choices=residual_feature_modes(),
        default="ball_context",
        help="Feature set used by the residual model.",
    )
    parser.add_argument(
        "--target-columns",
        nargs="+",
        default=evaluated_columns(),
        help="Residual output columns to train, for example b_x b_y.",
    )
    parser.add_argument("--history-frames", nargs="+", type=int, default=[6])
    parser.add_argument("--hidden-sizes", nargs="+", type=int, default=[256])
    parser.add_argument("--num-layers", nargs="+", type=int, default=[3])
    parser.add_argument("--dropouts", nargs="+", type=float, default=[0.10])
    parser.add_argument("--residual-scales", nargs="+", type=float, default=[0.18])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[64])
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[0.0007])
    parser.add_argument("--weight-decays", nargs="+", type=float, default=[0.0002])
    parser.add_argument("--endpoint-weights", nargs="+", type=float, default=[0.10])
    parser.add_argument("--mse-weights", nargs="+", type=float, default=[0.02])
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260624])
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument(
        "--frame-weight-ranges",
        default="",
        help="Optional comma-separated frame ranges and weights, for example 11-20:2.0,21-30:1.10.",
    )
    parser.add_argument(
        "--alphas",
        default="0,0.15,0.25,0.35,0.50,0.65,0.75,0.85,0.95,1.05",
        help="Comma-separated residual blend strengths to validate.",
    )
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--max-runs", type=int, help="Optional cap after grid expansion.")
    parser.add_argument("--model-output", type=Path, help="Optional checkpoint path for the best run.")
    parser.add_argument(
        "--all-model-output-dir",
        type=Path,
        help="Optional directory to save one checkpoint per grid run.",
    )
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
    parser.add_argument("--results-csv", type=Path, help="Optional CSV path for ranked results.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print expanded grid configurations without training.",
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


def build_grid_from_args(args: argparse.Namespace) -> list[TorchResidualMLPGridConfig]:
    configs = expand_torch_residual_grid(
        history_frames=args.history_frames,
        hidden_sizes=args.hidden_sizes,
        num_layers=args.num_layers,
        dropouts=args.dropouts,
        residual_scales=args.residual_scales,
        batch_sizes=args.batch_sizes,
        learning_rates=args.learning_rates,
        weight_decays=args.weight_decays,
        endpoint_weights=args.endpoint_weights,
        mse_weights=args.mse_weights,
        seeds=args.seeds,
    )
    if args.max_runs is not None:
        configs = configs[: args.max_runs]
    return configs


def result_row(result: GridSearchResult) -> dict[str, object]:
    row: dict[str, object] = {
        "run_index": result.run_index,
        "validation_error": result.validation_error,
        "alpha": result.alpha,
        "final_validation_loss": result.final_validation_loss,
        "final_train_loss": result.final_train_loss,
        "best_epoch": result.best_epoch,
        "model_path": "" if result.model_path is None else str(result.model_path),
    }
    row.update(result.config.metadata())
    return row


def write_results_csv(path: Path, results: list[GridSearchResult]) -> None:
    rows = [result_row(result) for result in rank_grid_results(results)]
    if not rows:
        raise ValueError("No results to write.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def best_alpha_zero_error(evaluations) -> float | None:
    for result in evaluations:
        if abs(result.alpha) < 1e-9:
            return result.evaluation.overall_average_error
    return None


def train_and_evaluate_config(
    *,
    run_index: int,
    config: TorchResidualMLPGridConfig,
    train_dataset,
    validation_dataset,
    validation_gt: Path,
    alphas: list[float],
    frame_weights: list[float] | None,
    epochs: int,
    patience: int,
    device_name: str,
    target_columns: list[str],
    model_path: Path | None,
    metadata: dict[str, str],
) -> tuple[GridSearchResult, float | None]:
    model, history, state = train_torch_residual_mlp(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
        residual_scale=config.residual_scale,
        epochs=epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        endpoint_weight=config.endpoint_weight,
        mse_weight=config.mse_weight,
        frame_weights=None if frame_weights is None else np.array(frame_weights),
        patience=patience,
        seed=config.seed,
        device_name=device_name,
    )
    predicted_validation_residuals = predict_torch_residual_mlp(
        model,
        validation_dataset.features,
        state["input_mean"],
        state["input_std"],
        state["device"],
        batch_size=config.batch_size,
    )
    evaluations = evaluate_neural_predictions(
        validation_dataset,
        predicted_validation_residuals,
        validation_gt,
        alphas,
        target_columns=target_columns,
    )
    best = evaluations[0]
    validation_error = best.evaluation.overall_average_error
    if validation_error is None:
        validation_error = float("inf")

    if model_path is not None:
        run_metadata = {
            **metadata,
            **config.metadata(),
            "validation_error": f"{validation_error:.6f}",
            "best_alpha": f"{best.alpha:.6f}",
        }
        save_torch_residual_mlp_checkpoint(
            path=model_path,
            model=model,
            input_mean=state["input_mean"],
            input_std=state["input_std"],
            history_frames=config.history_frames,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            residual_scale=config.residual_scale,
            alpha=best.alpha,
            target_columns=target_columns,
            metadata=run_metadata,
        )

    return (
        GridSearchResult(
            run_index=run_index,
            config=config,
            alpha=best.alpha,
            final_train_loss=history.train_loss[-1],
            validation_error=validation_error,
            final_validation_loss=history.validation_loss[-1],
            best_epoch=history.best_epoch,
            model_path=model_path,
        ),
        best_alpha_zero_error(evaluations),
    )


def main() -> None:
    args = parse_args()
    if args.residual_feature_mode != "standard":
        if args.train_heuristic is None or args.validation_heuristic is None:
            raise ValueError(
                f"{args.residual_feature_mode} requires --train-heuristic and --validation-heuristic."
            )

    configs = build_grid_from_args(args)
    if not configs:
        raise ValueError("Grid expansion produced no configurations.")

    print(f"Grid size: {len(configs)}")
    for idx, config in enumerate(configs, start=1):
        print(f"[{idx}/{len(configs)}] {config.summary()}")

    if args.dry_run:
        return

    import_torch()
    alphas = parse_alphas(args.alphas)
    frame_weights = parse_frame_weight_ranges(args.frame_weight_ranges)
    frame_weights_metadata = format_frame_weights(frame_weights)
    dataset_cache = {}
    results: list[GridSearchResult] = []
    baseline_error: float | None = None
    best_key = (float("inf"), float("inf"), 0)
    best_run_index: int | None = None

    with TemporaryDirectory() as temp_dir:
        temporary_model_dir = Path(temp_dir)
        for run_index, config in enumerate(configs, start=1):
            print(f"\nTraining run {run_index}/{len(configs)}: {config.summary()}")
            if config.history_frames not in dataset_cache:
                train_dataset = build_residual_dataset(
                    input_dir=args.train_input,
                    base_dir=args.train_base,
                    gt_dir=args.train_gt,
                    history_frames=config.history_frames,
                    target_columns=args.target_columns,
                    feature_mode=args.residual_feature_mode,
                    heuristic_dir=args.train_heuristic,
                )
                validation_dataset = build_residual_dataset(
                    input_dir=args.validation_input,
                    base_dir=args.validation_base,
                    gt_dir=args.validation_gt,
                    history_frames=config.history_frames,
                    target_columns=args.target_columns,
                    feature_mode=args.residual_feature_mode,
                    heuristic_dir=args.validation_heuristic,
                )
                dataset_cache[config.history_frames] = (train_dataset, validation_dataset)
            else:
                train_dataset, validation_dataset = dataset_cache[config.history_frames]

            candidate_model_dir = args.all_model_output_dir
            if candidate_model_dir is None and args.model_output is not None:
                candidate_model_dir = temporary_model_dir
            save_candidate_path = (
                candidate_model_dir / f"run-{run_index:03d}-{config.short_name()}.pt"
                if candidate_model_dir is not None
                else None
            )

            result, run_baseline_error = train_and_evaluate_config(
                run_index=run_index,
                config=config,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                validation_gt=args.validation_gt,
                alphas=alphas,
                frame_weights=frame_weights,
                epochs=args.epochs,
                patience=args.patience,
                device_name=args.device,
                target_columns=args.target_columns,
                model_path=save_candidate_path,
                metadata={
                    "base_kind": "precomputed",
                    "residual_feature_mode": args.residual_feature_mode,
                    "target_columns": ",".join(args.target_columns),
                    "frame_weights": frame_weights_metadata,
                },
            )
            if args.all_model_output_dir is None:
                result = replace(result, model_path=None)
            if baseline_error is None and run_baseline_error is not None:
                baseline_error = run_baseline_error

            result_key = (
                result.validation_error,
                result.final_validation_loss,
                result.run_index,
            )
            if result_key < best_key:
                best_key = result_key
                best_run_index = run_index
                if args.model_output is not None and save_candidate_path is not None:
                    args.model_output.parent.mkdir(parents=True, exist_ok=True)
                    args.model_output.write_bytes(save_candidate_path.read_bytes())

            results.append(result)
            print(
                "Run result: "
                f"validation_error={result.validation_error:.4f}, "
                f"alpha={result.alpha:.3f}, "
                f"final_val_loss={result.final_validation_loss:.6f}"
            )

    if args.model_output is not None and best_run_index is not None:
        results = [
            replace(result, model_path=args.model_output)
            if result.run_index == best_run_index
            else result
            for result in results
        ]

    report = build_grid_report(results, baseline_error)
    print()
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    if args.results_csv:
        write_results_csv(args.results_csv, results)


if __name__ == "__main__":
    try:
        main()
    except (PyTorchRequiredError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
