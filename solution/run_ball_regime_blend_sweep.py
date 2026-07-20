from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from stp_baseline.ball_regimes import REGIME_NAMES, classify_ball_regime, regime_counts
from stp_baseline.evaluation import (
    EvaluationResult,
    ObjectScore,
    SceneScore,
    read_tracking_frames,
)
from stp_baseline.neural_residual import write_prediction_frames
from stp_baseline.schema import evaluated_columns


@dataclass(frozen=True)
class RegimeSweepResult:
    weights: dict[str, float]
    evaluation: EvaluationResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ball-only blends with different weights per input ball regime."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input tracking directory.")
    parser.add_argument("--base", type=Path, required=True, help="Base submission directory.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate submission directory.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth directory.")
    parser.add_argument(
        "--regime",
        action="append",
        default=[],
        metavar="NAME:WEIGHTS",
        help="Regime-specific candidate weights, for example fast_goal:0.25,0.35,0.45.",
    )
    parser.add_argument(
        "--default-weights",
        default="0,0.05,0.10,0.20,0.30,0.35,0.40,0.50",
        help="Candidate weights used for regimes omitted from --regime.",
    )
    parser.add_argument("--output", type=Path, help="Optional markdown report path.")
    parser.add_argument("--write-best", type=Path, help="Optional directory for best blended frames.")
    parser.add_argument("--top", type=int, default=20, help="Rows to include in the sorted report table.")
    return parser.parse_args()


def parse_float_list(raw: str) -> tuple[float, ...]:
    values = tuple(float(value.strip()) for value in raw.split(",") if value.strip())
    if not values:
        raise ValueError("At least one weight is required.")
    return values


def parse_regime_weights(raw_items: list[str], default_weights: str) -> dict[str, tuple[float, ...]]:
    parsed = {name: parse_float_list(default_weights) for name in REGIME_NAMES}
    for raw in raw_items:
        if ":" not in raw:
            raise ValueError(f"Invalid regime weights '{raw}'. Expected NAME:WEIGHTS.")
        name, weights = raw.split(":", 1)
        name = name.strip()
        if name not in parsed:
            raise ValueError(f"Unknown ball regime '{name}'. Valid regimes: {', '.join(REGIME_NAMES)}.")
        parsed[name] = parse_float_list(weights)
    return parsed


def validate_frame_names(*frame_sets: dict[str, pd.DataFrame]) -> list[str]:
    names = sorted(frame_sets[0])
    for frames in frame_sets[1:]:
        if sorted(frames) != names:
            raise ValueError("Input, base, candidate, and ground-truth directories must share file names.")
    return names


def blend_by_regime(
    input_frames: dict[str, pd.DataFrame],
    base_frames: dict[str, pd.DataFrame],
    candidate_frames: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> dict[str, pd.DataFrame]:
    output: dict[str, pd.DataFrame] = {}
    for name in sorted(base_frames):
        regime = classify_ball_regime(input_frames[name]).name
        weight = weights[regime]
        frame = base_frames[name].copy()
        for column in ("b_x", "b_y"):
            frame[column] = np.round(
                (1.0 - weight) * base_frames[name][column].to_numpy(dtype=float)
                + weight * candidate_frames[name][column].to_numpy(dtype=float),
                4,
            )
        output[name] = frame
    return output


def evaluate_frames(
    names: list[str],
    prediction_frames: dict[str, pd.DataFrame],
    gt_frames: dict[str, pd.DataFrame],
) -> EvaluationResult:
    columns = evaluated_columns()
    scores: list[SceneScore] = []
    for name in names:
        prediction = prediction_frames[name]
        gt = gt_frames[name]
        object_scores: list[ObjectScore] = []
        distances_by_object = []
        for column_idx in range(0, len(columns), 2):
            x_col = columns[column_idx]
            y_col = columns[column_idx + 1]
            object_name = x_col[:-2]
            distances = np.sqrt(
                (prediction[x_col].to_numpy(dtype=float) - gt[x_col].to_numpy(dtype=float)) ** 2
                + (prediction[y_col].to_numpy(dtype=float) - gt[y_col].to_numpy(dtype=float)) ** 2
            )
            distances_by_object.append(distances)
            object_scores.append(
                ObjectScore(
                    name=object_name,
                    average_error=float(np.mean(distances)),
                    endpoint_error=float(distances[-1]),
                )
            )
        scores.append(
            SceneScore(
                filename=name,
                average_error=float(np.mean(np.concatenate(distances_by_object))),
                endpoint_error=float(np.mean([score.endpoint_error for score in object_scores])),
                object_scores=object_scores,
            )
        )
    return EvaluationResult(scores=scores)


def mean_endpoint_error(evaluation: EvaluationResult) -> float:
    return float(np.mean([score.endpoint_error for score in evaluation.scores]))


def build_report(
    args: argparse.Namespace,
    counts: dict[str, int],
    results: list[RegimeSweepResult],
) -> str:
    sorted_results = sorted(
        results,
        key=lambda result: result.evaluation.overall_average_error
        if result.evaluation.overall_average_error is not None
        else float("inf"),
    )
    best = sorted_results[0]
    lines = [
        "# Ball Regime Blend Sweep Report",
        "",
        f"- Input directory: `{args.input}`",
        f"- Base submission: `{args.base}`",
        f"- Candidate submission: `{args.candidate}`",
        f"- Ground truth: `{args.gt}`",
        f"- Evaluated combinations: `{len(results)}`",
        "",
        "## Regime Counts",
        "",
        "| Regime | Scenes |",
        "| --- | ---: |",
    ]
    for name in REGIME_NAMES:
        lines.append(f"| `{name}` | {counts[name]} |")

    lines.extend(
        [
            "",
            "## Best Result",
            "",
            *[f"- {name} weight: `{best.weights[name]:.3f}`" for name in REGIME_NAMES],
            f"- Overall average error: `{best.evaluation.overall_average_error:.4f}`",
            f"- Endpoint error: `{mean_endpoint_error(best.evaluation):.4f}`",
            "",
            f"## Top {min(args.top, len(sorted_results))}",
            "",
            "| "
            + " | ".join([f"{name} Weight" for name in REGIME_NAMES])
            + " | Overall Average Error | Endpoint Error |",
            "| "
            + " | ".join(["---:" for _ in REGIME_NAMES])
            + " | ---: | ---: |",
        ]
    )
    for result in sorted_results[: args.top]:
        lines.append(
            "| "
            + " | ".join(f"{result.weights[name]:.3f}" for name in REGIME_NAMES)
            + f" | {result.evaluation.overall_average_error:.4f} | "
            f"{mean_endpoint_error(result.evaluation):.4f} |"
        )

    lines.extend(["", "## Best Object Breakdown", "", "| Object | Average Error | Endpoint Error |", "| --- | ---: | ---: |"])
    for object_score in sorted(
        best.evaluation.object_scores,
        key=lambda score: score.average_error,
        reverse=True,
    ):
        lines.append(
            f"| `{object_score.name}` | {object_score.average_error:.4f} | "
            f"{object_score.endpoint_error:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    regime_options = parse_regime_weights(args.regime, args.default_weights)
    input_frames = read_tracking_frames(args.input)
    base_frames = read_tracking_frames(args.base)
    candidate_frames = read_tracking_frames(args.candidate)
    gt_frames = read_tracking_frames(args.gt)
    names = validate_frame_names(input_frames, base_frames, candidate_frames, gt_frames)
    counts = regime_counts({name: input_frames[name] for name in names})

    results = []
    for values in product(*[regime_options[name] for name in REGIME_NAMES]):
        weights = {name: value for name, value in zip(REGIME_NAMES, values)}
        prediction_frames = blend_by_regime(input_frames, base_frames, candidate_frames, weights)
        results.append(
            RegimeSweepResult(
                weights=weights,
                evaluation=evaluate_frames(names, prediction_frames, gt_frames),
            )
        )

    report = build_report(args, counts, results)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    if args.write_best:
        best = min(
            results,
            key=lambda result: result.evaluation.overall_average_error
            if result.evaluation.overall_average_error is not None
            else float("inf"),
        )
        write_prediction_frames(
            blend_by_regime(input_frames, base_frames, candidate_frames, best.weights),
            args.write_best,
        )


if __name__ == "__main__":
    main()
