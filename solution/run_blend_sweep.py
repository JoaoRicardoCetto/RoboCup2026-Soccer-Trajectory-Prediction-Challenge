from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stp_baseline.evaluation import (
    EvaluationResult,
    ObjectScore,
    SceneScore,
    read_tracking_frames,
)
from stp_baseline.neural_residual import write_prediction_frames
from stp_baseline.schema import evaluated_columns


@dataclass(frozen=True)
class BlendSweepResult:
    ball_weight: float
    player_weight: float
    evaluation: EvaluationResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate blend weights between a base submission and a candidate submission."
    )
    parser.add_argument("--base", type=Path, required=True, help="Base submission directory.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate submission directory.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth directory.")
    parser.add_argument(
        "--weights",
        default="0,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.38,0.40,0.42,0.45,0.50",
        help="Comma-separated candidate weights used for both ball and players.",
    )
    parser.add_argument(
        "--ball-weights",
        help="Optional comma-separated candidate weights for ball columns.",
    )
    parser.add_argument(
        "--player-weights",
        help="Optional comma-separated candidate weights for player columns.",
    )
    parser.add_argument("--output", type=Path, help="Optional markdown report path.")
    parser.add_argument("--write-best", type=Path, help="Optional directory for best blended frames.")
    parser.add_argument("--top", type=int, default=20, help="Rows to include in the sorted report table.")
    return parser.parse_args()


def parse_float_list(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("At least one weight is required.")
    return values


def validate_frame_names(*frame_sets: dict[str, pd.DataFrame]) -> list[str]:
    names = sorted(frame_sets[0])
    for frames in frame_sets[1:]:
        if sorted(frames) != names:
            raise ValueError("Base, candidate, and ground-truth directories must share file names.")
    return names


def frames_to_array(frames_by_name: dict[str, pd.DataFrame], names: list[str]) -> np.ndarray:
    columns = evaluated_columns()
    return np.stack(
        [
            frames_by_name[name][columns].to_numpy(dtype=np.float64)
            for name in names
        ]
    )


def column_weight_vector(ball_weight: float, player_weight: float) -> np.ndarray:
    return np.array(
        [
            ball_weight if column.startswith("b_") else player_weight
            for column in evaluated_columns()
        ],
        dtype=np.float64,
    )


def blend_frames(
    base_frames: dict[str, pd.DataFrame],
    candidate_frames: dict[str, pd.DataFrame],
    ball_weight: float,
    player_weight: float,
) -> dict[str, pd.DataFrame]:
    columns = evaluated_columns()
    output: dict[str, pd.DataFrame] = {}
    for name in sorted(base_frames):
        frame = base_frames[name].copy()
        for column in columns:
            weight = ball_weight if column.startswith("b_") else player_weight
            frame[column] = np.round(
                (1.0 - weight) * base_frames[name][column].to_numpy(dtype=float)
                + weight * candidate_frames[name][column].to_numpy(dtype=float),
                4,
            )
        output[name] = frame
    return output


def evaluate_blend(
    names: list[str],
    base_values: np.ndarray,
    candidate_values: np.ndarray,
    gt_values: np.ndarray,
    ball_weight: float,
    player_weight: float,
) -> BlendSweepResult:
    weights = column_weight_vector(ball_weight, player_weight).reshape(1, 1, -1)
    blended = (1.0 - weights) * base_values + weights * candidate_values
    delta = blended - gt_values
    x_delta = delta[:, :, 0::2]
    y_delta = delta[:, :, 1::2]
    distances = np.sqrt(x_delta**2 + y_delta**2)
    object_names = [column[:-2] for column in evaluated_columns()[0::2]]

    scores: list[SceneScore] = []
    for scene_idx, name in enumerate(names):
        scene_distances = distances[scene_idx]
        object_scores = [
            ObjectScore(
                name=object_name,
                average_error=float(np.mean(scene_distances[:, object_idx])),
                endpoint_error=float(scene_distances[-1, object_idx]),
            )
            for object_idx, object_name in enumerate(object_names)
        ]
        scores.append(
            SceneScore(
                filename=name,
                average_error=float(np.mean(scene_distances)),
                endpoint_error=float(np.mean(scene_distances[-1])),
                object_scores=object_scores,
            )
        )
    return BlendSweepResult(
        ball_weight=ball_weight,
        player_weight=player_weight,
        evaluation=EvaluationResult(scores=scores),
    )


def mean_endpoint_error(evaluation: EvaluationResult) -> float:
    return float(np.mean([score.endpoint_error for score in evaluation.scores]))


def build_report(
    base_dir: Path,
    candidate_dir: Path,
    gt_dir: Path,
    results: list[BlendSweepResult],
    top: int,
) -> str:
    sorted_results = sorted(
        results,
        key=lambda result: result.evaluation.overall_average_error
        if result.evaluation.overall_average_error is not None
        else float("inf"),
    )
    best = sorted_results[0]
    lines = [
        "# Blend Sweep Report",
        "",
        f"- Base submission: `{base_dir}`",
        f"- Candidate submission: `{candidate_dir}`",
        f"- Ground truth: `{gt_dir}`",
        f"- Evaluated combinations: `{len(results)}`",
        "",
        "## Best Result",
        "",
        f"- Ball candidate weight: `{best.ball_weight:.3f}`",
        f"- Player candidate weight: `{best.player_weight:.3f}`",
        f"- Overall average error: `{best.evaluation.overall_average_error:.4f}`",
        f"- Endpoint error: `{mean_endpoint_error(best.evaluation):.4f}`",
        "",
        f"## Top {min(top, len(sorted_results))}",
        "",
        "| Ball Weight | Player Weight | Overall Average Error | Endpoint Error |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for result in sorted_results[:top]:
        lines.append(
            f"| {result.ball_weight:.3f} | {result.player_weight:.3f} | "
            f"{result.evaluation.overall_average_error:.4f} | "
            f"{mean_endpoint_error(result.evaluation):.4f} |"
        )

    lines.extend(["", "## Best Object Breakdown", ""])
    lines.append("| Object | Average Error | Endpoint Error |")
    lines.append("| --- | ---: | ---: |")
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


def weight_pairs(args: argparse.Namespace) -> list[tuple[float, float]]:
    shared_weights = parse_float_list(args.weights)
    if args.ball_weights is None and args.player_weights is None:
        return [(weight, weight) for weight in shared_weights]

    ball_weights = parse_float_list(args.ball_weights) if args.ball_weights else shared_weights
    player_weights = (
        parse_float_list(args.player_weights) if args.player_weights else shared_weights
    )
    return [
        (ball_weight, player_weight)
        for ball_weight in ball_weights
        for player_weight in player_weights
    ]


def main() -> None:
    args = parse_args()
    pairs = weight_pairs(args)

    base_frames = read_tracking_frames(args.base)
    candidate_frames = read_tracking_frames(args.candidate)
    gt_frames = read_tracking_frames(args.gt)
    names = validate_frame_names(base_frames, candidate_frames, gt_frames)
    base_values = frames_to_array(base_frames, names)
    candidate_values = frames_to_array(candidate_frames, names)
    gt_values = frames_to_array(gt_frames, names)

    results = [
        evaluate_blend(
            names,
            base_values,
            candidate_values,
            gt_values,
            ball_weight,
            player_weight,
        )
        for ball_weight, player_weight in pairs
    ]
    report = build_report(args.base, args.candidate, args.gt, results, args.top)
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
            blend_frames(base_frames, candidate_frames, best.ball_weight, best.player_weight),
            args.write_best,
        )


if __name__ == "__main__":
    main()
