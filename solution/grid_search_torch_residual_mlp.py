from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stp_baseline.constants import PREDICT_FRAMES
from stp_baseline.doe import (
    DOE_FACTOR_COLUMNS,
    aggregate_doe_runs,
    expand_doe_runs,
    read_doe_design,
)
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


DOE_RUN_COLUMNS = [
    "run_index",
    "run_id",
    "configuration_id",
    "seed",
    *DOE_FACTOR_COLUMNS,
    "status",
    "error_message",
    "validation_error",
    "alpha",
    "final_validation_loss",
    "final_train_loss",
    "best_epoch",
    "baseline_error",
    "model_path",
]


@dataclass(frozen=True)
class ScheduledRun:
    run_index: int
    config: TorchResidualMLPGridConfig
    run_id: str | None = None
    configuration_id: str | None = None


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
    parser.add_argument("--max-runs", type=int, help="Optional cap after configuration expansion.")
    parser.add_argument("--model-output", type=Path, help="Optional checkpoint path for the best run.")
    parser.add_argument(
        "--all-model-output-dir",
        type=Path,
        help="Optional directory to save one checkpoint per run.",
    )
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
    parser.add_argument("--results-csv", type=Path, help="Optional CSV path for ranked grid results.")
    parser.add_argument(
        "--design-csv",
        type=Path,
        help="Run the fixed DoE configurations in this design CSV instead of a Cartesian grid.",
    )
    parser.add_argument(
        "--doe-design-type",
        choices=("full_factorial", "custom"),
        default="full_factorial",
        help="Validation policy for --design-csv. The original screening remains full_factorial.",
    )
    parser.add_argument(
        "--doe-design-name",
        default="",
        help="Optional label written to the DoE report for a custom design.",
    )
    parser.add_argument(
        "--doe-runs-csv",
        type=Path,
        help="Raw per-configuration and per-seed DoE execution CSV.",
    )
    parser.add_argument(
        "--doe-summary-csv",
        type=Path,
        help="Aggregated per-configuration DoE summary CSV.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="In DoE mode, skip run_id values already completed in --doe-runs-csv.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print expanded configurations without training.",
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


def build_doe_runs_from_args(args: argparse.Namespace) -> list[ScheduledRun]:
    if args.design_csv is None:
        raise ValueError("--design-csv is required to build DoE runs.")
    design_type = getattr(args, "doe_design_type", "full_factorial")
    design = read_doe_design(args.design_csv, validate_levels=design_type == "full_factorial")
    if design_type == "full_factorial":
        expected_configuration_count = 2 ** len(DOE_FACTOR_COLUMNS)
        if len(design) != expected_configuration_count:
            raise ValueError(
                f"The full factorial DoE requires {expected_configuration_count} configurations, "
                f"but {args.design_csv} contains {len(design)}."
            )
        if design.duplicated(DOE_FACTOR_COLUMNS).any():
            raise ValueError("The full factorial DoE design contains duplicate hyperparameter combinations.")
    expanded = expand_doe_runs(design, args.seeds)
    if args.max_runs is not None:
        expanded = expanded.head(args.max_runs).copy()

    scheduled: list[ScheduledRun] = []
    for run_index, row in enumerate(expanded.to_dict("records"), start=1):
        config = TorchResidualMLPGridConfig(
            history_frames=int(row["history_frames"]),
            hidden_size=int(row["hidden_size"]),
            num_layers=int(row["num_layers"]),
            dropout=float(row["dropout"]),
            residual_scale=float(row["residual_scale"]),
            batch_size=int(row["batch_size"]),
            learning_rate=float(row["learning_rate"]),
            weight_decay=float(row["weight_decay"]),
            endpoint_weight=float(row["endpoint_weight"]),
            mse_weight=float(row["mse_weight"]),
            seed=int(row["seed"]),
        )
        scheduled.append(
            ScheduledRun(
                run_index=run_index,
                config=config,
                run_id=str(row["run_id"]),
                configuration_id=str(row["configuration_id"]),
            )
        )
    return scheduled


def build_scheduled_runs(args: argparse.Namespace) -> list[ScheduledRun]:
    if args.design_csv is not None:
        return build_doe_runs_from_args(args)
    return [
        ScheduledRun(run_index=index, config=config)
        for index, config in enumerate(build_grid_from_args(args), start=1)
    ]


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


def configure_doe_mode(args: argparse.Namespace) -> None:
    """Apply and validate controls that must not vary in this experiment."""
    if args.design_csv is None:
        return
    if args.device == "auto":
        args.device = "cuda"
    elif not args.device.startswith("cuda"):
        raise ValueError("The residual MLP DoE requires a CUDA device, for example --device cuda.")
    if args.results_csv is not None:
        raise ValueError("Use --doe-runs-csv and --doe-summary-csv in DoE mode, not --results-csv.")
    if args.residual_feature_mode != "ball_context":
        raise ValueError("The residual MLP DoE requires --residual-feature-mode ball_context.")
    if args.frame_weight_ranges.strip():
        raise ValueError("The residual MLP DoE does not use temporal frame weights.")
    alphas = parse_alphas(args.alphas)
    default_alphas = parse_alphas("0,0.15,0.25,0.35,0.50,0.65,0.75,0.85,0.95,1.05")
    if alphas == default_alphas:
        args.alphas = "0.75"
    elif alphas != [0.75]:
        raise ValueError("The residual MLP DoE requires --alphas 0.75.")
    if args.epochs == 600:
        args.epochs = 200
    elif args.epochs != 200:
        raise ValueError("The residual MLP DoE requires --epochs 200.")
    if args.patience == 60:
        args.patience = 40
    elif args.patience != 40:
        raise ValueError("The residual MLP DoE requires --patience 40.")
    if args.doe_design_type == "full_factorial":
        expected_seeds = [20260624, 20260625, 20260626]
        if args.seeds == [20260624]:
            args.seeds = expected_seeds
        elif args.seeds != expected_seeds:
            raise ValueError(
                "The full-factorial residual MLP DoE requires seeds 20260624 20260625 20260626 in this order."
            )
    elif not args.seeds or len(args.seeds) != len(set(args.seeds)):
        raise ValueError("A custom DoE requires one or more unique --seeds values.")

    root = args.design_csv.parent
    args.doe_runs_csv = args.doe_runs_csv or root / "runs.csv"
    args.doe_summary_csv = args.doe_summary_csv or root / "configuration_summary.csv"
    args.report = args.report or root / "report.md"
    args.model_output = args.model_output or root / "best_model.pt"


def doe_row_for_schedule(schedule: ScheduledRun) -> dict[str, object]:
    if schedule.run_id is None or schedule.configuration_id is None:
        raise ValueError("DoE schedules require run_id and configuration_id.")
    config = schedule.config
    return {
        "run_index": schedule.run_index,
        "run_id": schedule.run_id,
        "configuration_id": schedule.configuration_id,
        "seed": config.seed,
        "history_frames": config.history_frames,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_layers,
        "dropout": config.dropout,
        "residual_scale": config.residual_scale,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "endpoint_weight": config.endpoint_weight,
        "mse_weight": config.mse_weight,
        "status": "pending",
        "error_message": "",
        "validation_error": np.nan,
        "alpha": np.nan,
        "final_validation_loss": np.nan,
        "final_train_loss": np.nan,
        "best_epoch": np.nan,
        "baseline_error": np.nan,
        "model_path": "",
    }


def load_doe_run_rows(scheduled_runs: list[ScheduledRun], args: argparse.Namespace) -> dict[str, dict[str, object]]:
    rows = {str(run.run_id): doe_row_for_schedule(run) for run in scheduled_runs}
    if not args.resume or args.doe_runs_csv is None or not args.doe_runs_csv.is_file():
        return rows

    existing = pd.read_csv(args.doe_runs_csv)
    if "run_id" not in existing.columns:
        raise ValueError(f"Cannot resume: {args.doe_runs_csv} has no run_id column.")
    immutable = {"run_index", "run_id", "configuration_id", "seed", *DOE_FACTOR_COLUMNS}
    for record in existing.to_dict("records"):
        run_id = str(record.get("run_id", ""))
        if run_id not in rows:
            continue
        for column in DOE_RUN_COLUMNS:
            if column in record and column not in immutable:
                rows[run_id][column] = record[column]
    return rows


def write_doe_runs_csv(path: Path, rows: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows.values(), columns=DOE_RUN_COLUMNS).sort_values("run_index")
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    dataframe.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def write_doe_summary_csv(path: Path, rows: dict[str, dict[str, object]]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = aggregate_doe_runs(pd.DataFrame(rows.values(), columns=DOE_RUN_COLUMNS))
    summary.to_csv(path, index=False)
    return summary


def build_doe_report(
    summary: pd.DataFrame,
    rows: dict[str, dict[str, object]],
    model_output: Path | None,
    design_name: str,
) -> str:
    status_counts = pd.Series([row["status"] for row in rows.values()]).value_counts()
    lines = [
        "# Residual MLP DoE Report",
        "",
        f"- Design: {design_name}",
        f"- Planned runs: `{len(rows)}`",
        f"- Completed runs: `{int(status_counts.get('completed', 0))}`",
        f"- Failed runs: `{int(status_counts.get('failed', 0))}`",
        f"- Pending runs: `{int(status_counts.get('pending', 0))}`",
    ]
    if summary.empty:
        lines.append("- No completed configuration is available yet.")
        return "\n".join(lines)

    best = summary.iloc[0]
    lines.extend(
        [
            f"- Best configuration: `{best['configuration_id']}`",
            f"- Mean validation error: `{best['mean_validation_error']:.6f}`",
            f"- Validation error standard deviation: `{best['std_validation_error']:.6f}`",
            f"- Completed seeds: `{int(best['seed_count'])}`",
        ]
    )
    if model_output is not None and model_output.is_file():
        lines.append(f"- Best model checkpoint: `{model_output}`")
    lines.extend(
        [
            "",
            "| Configuration | Mean Validation Error | Std | Seeds |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for _, row in summary.iterrows():
        std = row["std_validation_error"]
        std_text = "" if pd.isna(std) else f"{std:.6f}"
        lines.append(
            f"| {row['configuration_id']} | {row['mean_validation_error']:.6f} | "
            f"{std_text} | {int(row['seed_count'])} |"
        )
    return "\n".join(lines)


def update_doe_artifacts(args: argparse.Namespace, rows: dict[str, dict[str, object]]) -> pd.DataFrame:
    if args.doe_runs_csv is None or args.doe_summary_csv is None:
        raise ValueError("DoE artifact paths were not configured.")
    write_doe_runs_csv(args.doe_runs_csv, rows)
    return write_doe_summary_csv(args.doe_summary_csv, rows)


def doe_design_name(args: argparse.Namespace) -> str:
    if args.doe_design_name.strip():
        return args.doe_design_name.strip()
    if args.doe_design_type == "full_factorial":
        return "full two-level factorial `2^10`"
    return "custom design"


def main() -> None:
    args = parse_args()
    configure_doe_mode(args)
    is_doe = args.design_csv is not None
    if args.residual_feature_mode != "standard":
        if args.train_heuristic is None or args.validation_heuristic is None:
            raise ValueError(
                f"{args.residual_feature_mode} requires --train-heuristic and --validation-heuristic."
            )

    scheduled_runs = build_scheduled_runs(args)
    if not scheduled_runs:
        raise ValueError("Configuration expansion produced no runs.")

    if is_doe:
        configuration_count = len({run.configuration_id for run in scheduled_runs})
        print(
            f"DoE schedule: {len(scheduled_runs)} runs / {configuration_count} configurations / "
            f"{len(args.seeds)} seeds"
        )
    else:
        print(f"Grid size: {len(scheduled_runs)}")
    runs_to_print = scheduled_runs
    if is_doe and args.dry_run and len(scheduled_runs) > 20:
        runs_to_print = [*scheduled_runs[:10], *scheduled_runs[-10:]]
    for run in runs_to_print:
        prefix = "" if run.run_id is None else f"{run.run_id}: "
        print(f"[{run.run_index}/{len(scheduled_runs)}] {prefix}{run.config.summary()}")
    if len(runs_to_print) != len(scheduled_runs):
        print(f"... {len(scheduled_runs) - len(runs_to_print)} scheduled runs omitted from dry-run output ...")

    if args.dry_run:
        return

    torch, _, _, _ = import_torch()
    if is_doe and not torch.cuda.is_available():
        raise ValueError(
            "CUDA was requested for the residual MLP DoE but PyTorch cannot access a CUDA device."
        )
    alphas = parse_alphas(args.alphas)
    frame_weights = parse_frame_weight_ranges(args.frame_weight_ranges)
    frame_weights_metadata = format_frame_weights(frame_weights)
    dataset_cache = {}
    results: list[GridSearchResult] = []
    candidate_paths: dict[int, Path] = {}
    baseline_error: float | None = None
    best_key = (float("inf"), float("inf"), 0)
    best_run_index: int | None = None
    doe_rows = load_doe_run_rows(scheduled_runs, args) if is_doe else {}
    if is_doe:
        update_doe_artifacts(args, doe_rows)

    with TemporaryDirectory() as temp_dir:
        temporary_model_dir = Path(temp_dir)
        for schedule in scheduled_runs:
            config = schedule.config
            if is_doe and schedule.run_id is not None:
                existing_status = str(doe_rows[schedule.run_id].get("status", "pending"))
                if args.resume and existing_status == "completed":
                    print(f"Skipping completed DoE run: {schedule.run_id}")
                    continue

            print(f"\nTraining run {schedule.run_index}/{len(scheduled_runs)}: {config.summary()}")
            try:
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

                if is_doe:
                    candidate_model_dir = args.all_model_output_dir or args.model_output.parent / ".candidate_models"
                else:
                    candidate_model_dir = args.all_model_output_dir
                    if candidate_model_dir is None and args.model_output is not None:
                        candidate_model_dir = temporary_model_dir
                if candidate_model_dir is not None:
                    candidate_model_dir.mkdir(parents=True, exist_ok=True)
                save_candidate_path = (
                    candidate_model_dir
                    / (
                        f"{schedule.run_id}.pt"
                        if is_doe and schedule.run_id is not None
                        else f"run-{schedule.run_index:03d}-{config.short_name()}.pt"
                    )
                    if candidate_model_dir is not None
                    else None
                )

                result, run_baseline_error = train_and_evaluate_config(
                    run_index=schedule.run_index,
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
                    best_run_index = schedule.run_index

                results.append(result)
                if save_candidate_path is not None and save_candidate_path.is_file():
                    candidate_paths[result.run_index] = save_candidate_path

                if is_doe and schedule.run_id is not None:
                    row = doe_rows[schedule.run_id]
                    row.update(
                        {
                            "status": "completed",
                            "error_message": "",
                            "validation_error": result.validation_error,
                            "alpha": result.alpha,
                            "final_validation_loss": result.final_validation_loss,
                            "final_train_loss": result.final_train_loss,
                            "best_epoch": result.best_epoch,
                            "baseline_error": run_baseline_error,
                            "model_path": "" if save_candidate_path is None else str(save_candidate_path),
                        }
                    )
                    update_doe_artifacts(args, doe_rows)

                print(
                    "Run result: "
                    f"validation_error={result.validation_error:.4f}, "
                    f"alpha={result.alpha:.3f}, "
                    f"final_val_loss={result.final_validation_loss:.6f}"
                )
            except Exception as exc:
                if not is_doe or schedule.run_id is None:
                    raise
                doe_rows[schedule.run_id].update(
                    {
                        "status": "failed",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    }
                )
                update_doe_artifacts(args, doe_rows)
                print(f"DoE run failed and was recorded: {schedule.run_id}: {exc}", file=sys.stderr)

        if is_doe:
            summary = update_doe_artifacts(args, doe_rows)
            if not summary.empty and args.model_output is not None:
                best_configuration_id = str(summary.iloc[0]["configuration_id"])
                matching_rows = [
                    row
                    for row in doe_rows.values()
                    if row["configuration_id"] == best_configuration_id
                    and str(row.get("model_path", ""))
                    and Path(str(row["model_path"])).is_file()
                ]
                if matching_rows:
                    selected_row = min(
                        matching_rows,
                        key=lambda row: (
                            float(row["validation_error"]),
                            float(row["final_validation_loss"]),
                            int(row["run_index"]),
                        ),
                    )
                    args.model_output.parent.mkdir(parents=True, exist_ok=True)
                    args.model_output.write_bytes(Path(str(selected_row["model_path"])).read_bytes())
                    doe_rows[str(selected_row["run_id"])]["model_path"] = str(args.model_output)
                    summary = update_doe_artifacts(args, doe_rows)
        elif args.model_output is not None and best_run_index is not None:
            selected_path = candidate_paths.get(best_run_index)
            if selected_path is not None:
                args.model_output.parent.mkdir(parents=True, exist_ok=True)
                args.model_output.write_bytes(selected_path.read_bytes())
                results = [
                    replace(result, model_path=args.model_output)
                    if result.run_index == best_run_index
                    else result
                    for result in results
                ]

    if is_doe:
        summary = update_doe_artifacts(args, doe_rows)
        report = build_doe_report(summary, doe_rows, args.model_output, doe_design_name(args))
    else:
        report = build_grid_report(results, baseline_error)

    print()
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
    if args.results_csv:
        if is_doe:
            raise ValueError("Use --doe-runs-csv and --doe-summary-csv in DoE mode, not --results-csv.")
        write_results_csv(args.results_csv, results)


if __name__ == "__main__":
    try:
        main()
    except (PyTorchRequiredError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
