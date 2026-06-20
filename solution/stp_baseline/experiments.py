from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import ATTACKING_CONFIG, BASELINE_CONFIG, CONSERVATIVE_CONFIG, PredictionConfig
from .constants import PREDICT_FRAMES
from .evaluation import (
    EvaluationResult,
    compute_scene_score,
    read_tracking_frames,
    tracking_files,
)
from .submission import generate_submission_frame


def curated_experiment_configs() -> list[PredictionConfig]:
    configs = [
        BASELINE_CONFIG,
        CONSERVATIVE_CONFIG,
        ATTACKING_CONFIG,
    ]

    ball_values = [
        (0.75, 0.90, 0.00),
        (0.75, 0.94, 0.05),
        (0.90, 0.94, 0.10),
        (1.00, 0.94, 0.15),
        (1.10, 0.96, 0.15),
        (1.25, 0.97, 0.25),
    ]
    player_values = [
        (0.25, 0.94, 0.00),
        (0.35, 0.96, 0.20),
        (0.50, 0.98, 0.35),
        (0.60, 0.99, 0.50),
    ]
    support_values = [
        (0.00, 5.0, 0.50),
        (0.25, 5.0, 0.50),
        (0.40, 5.0, 0.50),
        (0.55, 5.0, 0.50),
        (0.40, 10.0, 0.50),
    ]
    velocity_windows = [5, 8, 12]

    for window in velocity_windows:
        for ball_target_weight, ball_decay, ball_target_y_scale in ball_values:
            for player_velocity_weight, player_decay, focus_weight in player_values:
                for support_weight, support_goal_margin, support_y_target_weight in support_values:
                    name = (
                        f"w{window}_bt{ball_target_weight:g}_bd{ball_decay:g}"
                        f"_bys{ball_target_y_scale:g}_pv{player_velocity_weight:g}"
                        f"_pd{player_decay:g}_fw{focus_weight:g}"
                        f"_sw{support_weight:g}_sgm{support_goal_margin:g}"
                    )
                    configs.append(
                        replace(
                            BASELINE_CONFIG,
                            name=name,
                            velocity_window=window,
                            ball_target_weight=ball_target_weight,
                            ball_decay=ball_decay,
                            ball_target_y_scale=ball_target_y_scale,
                            player_velocity_weight=player_velocity_weight,
                            player_decay=player_decay,
                            focus_weight=focus_weight,
                            support_weight=support_weight,
                            support_goal_margin=support_goal_margin,
                            support_y_target_weight=support_y_target_weight,
                        )
                    )

    seen: set[str] = set()
    unique_configs: list[PredictionConfig] = []
    for config in configs:
        if config.name not in seen:
            unique_configs.append(config)
            seen.add(config.name)
    return unique_configs


def rank_configs(
    input_dir: Path,
    gt_dir: Path,
    configs: list[PredictionConfig],
    frames: int = PREDICT_FRAMES,
) -> list[tuple[PredictionConfig, EvaluationResult]]:
    results: list[tuple[PredictionConfig, EvaluationResult]] = []
    input_paths = {path.name: path for path in tracking_files(input_dir)}
    input_frames = {
        path.name: pd.read_csv(path)
        for path in tracking_files(input_dir)
    }
    gt_frames = read_tracking_frames(gt_dir)

    for config in configs:
        scores = []
        for filename, input_df in input_frames.items():
            gt_df = gt_frames.get(filename)
            if gt_df is None:
                continue

            prediction_df = generate_submission_frame(
                input_path=input_paths[filename],
                df=input_df,
                frames=frames,
                config=config,
            ).set_index("#")
            scores.append(compute_scene_score(filename, prediction_df, gt_df))

        evaluation = EvaluationResult(scores=scores)
        if evaluation.overall_average_error is not None:
            results.append((config, evaluation))

    return sorted(
        results,
        key=lambda item: item[1].overall_average_error
        if item[1].overall_average_error is not None
        else float("inf"),
    )


def build_experiment_report(
    input_dir: Path,
    gt_dir: Path,
    ranked_results: list[tuple[PredictionConfig, EvaluationResult]],
    top_n: int = 10,
) -> str:
    lines = [
        "# Heuristic Experiment Report",
        "",
        f"- Input directory: `{input_dir}`",
        f"- Ground-truth directory: `{gt_dir}`",
        f"- Evaluated configurations: {len(ranked_results)}",
        "",
    ]

    if not ranked_results:
        lines.append("No valid experiment results were produced.")
        lines.append("")
        return "\n".join(lines)

    best_config, best_evaluation = ranked_results[0]
    best_error = best_evaluation.overall_average_error
    lines.extend(
        [
            "## Best Configuration",
            "",
            f"- Name: `{best_config.name}`",
            f"- Overall average error: `{best_error:.4f}`",
            "",
            "| Parameter | Value |",
            "| --- | ---: |",
        ]
    )

    for key, value in best_config.to_dict().items():
        if key == "name":
            continue
        lines.append(f"| `{key}` | `{value}` |")

    lines.extend(
        [
            "",
            f"## Top {min(top_n, len(ranked_results))}",
            "",
            "| Rank | Profile | Overall Average Error | Endpoint Error |",
            "| ---: | --- | ---: | ---: |",
        ]
    )

    for rank, (config, evaluation) in enumerate(ranked_results[:top_n], start=1):
        score = evaluation.scores[0]
        lines.append(
            f"| {rank} | `{config.name}` | "
            f"{evaluation.overall_average_error:.4f} | {score.endpoint_error:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)
