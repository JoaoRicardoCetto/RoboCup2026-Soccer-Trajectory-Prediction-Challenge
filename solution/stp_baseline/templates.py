from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .config import PredictionConfig
from .constants import BALL_X_LIMIT, BALL_Y_LIMIT, PLAYER_X_LIMIT, PLAYER_Y_LIMIT, PREDICT_FRAMES
from .evaluation import EvaluationResult, compute_scene_score, read_tracking_frames
from .schema import evaluated_columns
from .submission import generate_submission

TEMPLATE_FEATURE_MODES = ("position", "ball_motion", "motion")
ATTACK_CONTEXT_PLAYERS = ["l9", "l10", "l11", "l8", "l7"]


def object_names() -> list[str]:
    columns = evaluated_columns()
    return [columns[idx][:-2] for idx in range(0, len(columns), 2)]


def template_feature_modes() -> tuple[str, ...]:
    return TEMPLATE_FEATURE_MODES


def averaged_velocity(df: pd.DataFrame, prefix: str, window: int = 5) -> tuple[float, float]:
    vx_col = f"{prefix}_vx"
    vy_col = f"{prefix}_vy"
    if vx_col in df.columns and vy_col in df.columns:
        recent_velocity = df[[vx_col, vy_col]].tail(window).to_numpy(dtype=float)
        if len(recent_velocity) > 0:
            return float(np.mean(recent_velocity[:, 0])), float(np.mean(recent_velocity[:, 1]))

    x_col = f"{prefix}_x"
    y_col = f"{prefix}_y"
    recent_positions = df[[x_col, y_col]].tail(window + 1).to_numpy(dtype=float)
    if len(recent_positions) < 2:
        return 0.0, 0.0

    delta = recent_positions[-1] - recent_positions[0]
    steps = max(len(recent_positions) - 1, 1)
    return float(delta[0] / steps), float(delta[1] / steps)


def append_position_feature(values: list[float], df: pd.DataFrame, prefix: str, weight: float) -> None:
    x_limit = BALL_X_LIMIT if prefix == "b" else PLAYER_X_LIMIT
    y_limit = BALL_Y_LIMIT if prefix == "b" else PLAYER_Y_LIMIT
    row = df.iloc[-1]
    values.extend(
        [
            weight * float(row[f"{prefix}_x"]) / x_limit,
            weight * float(row[f"{prefix}_y"]) / y_limit,
        ]
    )


def append_motion_feature(values: list[float], df: pd.DataFrame, prefix: str, weight: float) -> None:
    max_speed = 3.0 if prefix == "b" else 1.2
    vx, vy = averaged_velocity(df, prefix)
    speed = float(np.hypot(vx, vy))
    if speed > 1e-6:
        dir_x = vx / speed
        dir_y = vy / speed
    else:
        dir_x = 0.0
        dir_y = 0.0

    values.extend(
        [
            weight * np.clip(vx / max_speed, -1.0, 1.0),
            weight * np.clip(vy / max_speed, -1.0, 1.0),
            weight * np.clip(speed / max_speed, 0.0, 1.0),
            weight * dir_x,
            weight * dir_y,
        ]
    )


def scene_feature(df: pd.DataFrame, feature_mode: str = "position") -> np.ndarray:
    if feature_mode not in TEMPLATE_FEATURE_MODES:
        raise ValueError(f"Unknown template feature mode: {feature_mode}")

    row = df.iloc[-1]
    values: list[float] = []
    append_position_feature(values, df, "b", weight=2.0 if feature_mode == "motion" else 1.0)

    if feature_mode in ("ball_motion", "motion"):
        append_motion_feature(values, df, "b", weight=0.35 if feature_mode == "ball_motion" else 2.0)
        values.extend(
            [
                (0.20 if feature_mode == "ball_motion" else 1.0)
                * (BALL_X_LIMIT - float(row["b_x"]))
                / (2.0 * BALL_X_LIMIT),
                (0.20 if feature_mode == "ball_motion" else 1.0)
                * float(row["b_y"])
                / BALL_Y_LIMIT,
            ]
        )

    ball_x = float(row["b_x"])
    ball_y = float(row["b_y"])
    for player in ATTACK_CONTEXT_PLAYERS:
        append_position_feature(values, df, player, weight=1.0)
        if feature_mode == "motion":
            append_motion_feature(values, df, player, weight=0.6)
            player_x = float(row[f"{player}_x"])
            player_y = float(row[f"{player}_y"])
            relative_x = (player_x - ball_x) / (2.0 * PLAYER_X_LIMIT)
            relative_y = (player_y - ball_y) / (2.0 * PLAYER_Y_LIMIT)
            distance = float(np.hypot(player_x - ball_x, player_y - ball_y)) / 70.0
            values.extend([0.8 * relative_x, 0.8 * relative_y, 0.8 * distance])

    return np.array(values, dtype=float)


def build_scene_feature_cache(
    frames_by_name: dict[str, pd.DataFrame],
    feature_mode: str,
) -> dict[str, np.ndarray]:
    return {
        name: scene_feature(frame, feature_mode)
        for name, frame in frames_by_name.items()
    }


def choose_template_names(
    target_name: str,
    input_frames: dict[str, pd.DataFrame],
    leave_one_out: bool,
    template_count: int = 1,
    feature_mode: str = "position",
    feature_cache: dict[str, np.ndarray] | None = None,
) -> list[str]:
    if template_count <= 0:
        raise ValueError("template_count must be positive.")

    candidates = sorted(input_frames)
    if leave_one_out:
        candidates = [name for name in candidates if name != target_name]
    if not candidates:
        return []

    if feature_cache is None:
        feature_cache = build_scene_feature_cache(input_frames, feature_mode)

    target_feature = feature_cache[target_name]
    ranked = sorted(
        candidates,
        key=lambda name: float(np.linalg.norm(target_feature - feature_cache[name])),
    )
    return ranked[:template_count]


def choose_template_names_from_library(
    target_name: str,
    target_df: pd.DataFrame,
    template_input_frames: dict[str, pd.DataFrame],
    exclude_matching_name: bool = True,
    template_count: int = 1,
    feature_mode: str = "position",
    target_feature: np.ndarray | None = None,
    template_feature_cache: dict[str, np.ndarray] | None = None,
) -> list[str]:
    if template_count <= 0:
        raise ValueError("template_count must be positive.")

    candidates = sorted(template_input_frames)
    if exclude_matching_name:
        candidates = [name for name in candidates if name != target_name]
    if not candidates:
        return []

    if target_feature is None:
        target_feature = scene_feature(target_df, feature_mode)
    if template_feature_cache is None:
        template_feature_cache = build_scene_feature_cache(template_input_frames, feature_mode)

    ranked = sorted(
        candidates,
        key=lambda name: float(
            np.linalg.norm(target_feature - template_feature_cache[name])
        ),
    )
    return ranked[:template_count]


def build_template_prediction_from_library(
    target_input: pd.DataFrame,
    template_names: list[str],
    template_input_frames: dict[str, pd.DataFrame],
    template_gt_frames: dict[str, pd.DataFrame],
    heuristic_df: pd.DataFrame,
) -> pd.DataFrame:
    output_df = heuristic_df.copy()

    if not template_names:
        return output_df

    weight = 1.0 / len(template_names)
    for obj in object_names():
        target_x = float(target_input[f"{obj}_x"].iloc[-1])
        target_y = float(target_input[f"{obj}_y"].iloc[-1])
        dx = np.zeros(len(output_df), dtype=float)
        dy = np.zeros(len(output_df), dtype=float)

        for template_name in template_names:
            template_input = template_input_frames[template_name]
            template_gt = template_gt_frames[template_name]
            template_x = float(template_input[f"{obj}_x"].iloc[-1])
            template_y = float(template_input[f"{obj}_y"].iloc[-1])
            dx += weight * (template_gt[f"{obj}_x"].to_numpy(dtype=float) - template_x)
            dy += weight * (template_gt[f"{obj}_y"].to_numpy(dtype=float) - template_y)

        output_df[f"{obj}_x"] = target_x + dx
        output_df[f"{obj}_y"] = target_y + dy

    return output_df


def build_template_prediction(
    target_name: str,
    template_names: list[str],
    input_frames: dict[str, pd.DataFrame],
    gt_frames: dict[str, pd.DataFrame],
    heuristic_df: pd.DataFrame,
) -> pd.DataFrame:
    return build_template_prediction_from_library(
        target_input=input_frames[target_name],
        template_names=template_names,
        template_input_frames=input_frames,
        template_gt_frames=gt_frames,
        heuristic_df=heuristic_df,
    )


def blend_predictions(
    heuristic_df: pd.DataFrame,
    template_df: pd.DataFrame,
    template_weight: float,
    ball_template_weight: float | None = None,
    player_template_weight: float | None = None,
) -> pd.DataFrame:
    output_df = heuristic_df.copy()
    for column in evaluated_columns():
        if column.startswith("b_"):
            weight = template_weight if ball_template_weight is None else ball_template_weight
        else:
            weight = template_weight if player_template_weight is None else player_template_weight

        output_df[column] = (
            (1.0 - weight) * heuristic_df[column].to_numpy(dtype=float)
            + weight * template_df[column].to_numpy(dtype=float)
        )
    return output_df


def generate_template_blend_submission(
    input_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    output_dir: Path,
    config: PredictionConfig,
    template_weight: float,
    template_count: int = 1,
    ball_template_weight: float | None = None,
    player_template_weight: float | None = None,
    template_feature_mode: str = "position",
    leave_one_out: bool = True,
    frames: int = PREDICT_FRAMES,
    verbose: bool = True,
) -> None:
    input_frames = read_tracking_frames(input_dir)
    template_input_frames = read_tracking_frames(template_input_dir)
    template_gt_frames = read_tracking_frames(template_gt_dir)
    input_feature_cache = build_scene_feature_cache(input_frames, template_feature_mode)
    template_feature_cache = build_scene_feature_cache(template_input_frames, template_feature_mode)

    with TemporaryDirectory() as temp_dir:
        heuristic_dir = Path(temp_dir) / "heuristic"
        generate_submission(input_dir, heuristic_dir, frames, config, verbose=False)
        heuristic_frames = read_tracking_frames(heuristic_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        for target_name, heuristic_df in heuristic_frames.items():
            template_names = choose_template_names_from_library(
                target_name=target_name,
                target_df=input_frames[target_name],
                template_input_frames=template_input_frames,
                exclude_matching_name=leave_one_out,
                template_count=template_count,
                feature_mode=template_feature_mode,
                target_feature=input_feature_cache[target_name],
                template_feature_cache=template_feature_cache,
            )
            template_df = build_template_prediction_from_library(
                target_input=input_frames[target_name],
                template_names=template_names,
                template_input_frames=template_input_frames,
                template_gt_frames=template_gt_frames,
                heuristic_df=heuristic_df,
            )
            output_df = blend_predictions(
                heuristic_df,
                template_df,
                template_weight,
                ball_template_weight=ball_template_weight,
                player_template_weight=player_template_weight,
            )
            output_path = output_dir / target_name
            output_df.to_csv(output_path)
            if verbose:
                print(f"Wrote {output_path}")


def evaluate_template_blend(
    input_dir: Path,
    gt_dir: Path,
    config: PredictionConfig,
    template_weights: list[float],
    template_count: int = 1,
    template_feature_mode: str = "position",
    leave_one_out: bool = True,
    frames: int = PREDICT_FRAMES,
) -> list[tuple[float, EvaluationResult]]:
    input_frames = read_tracking_frames(input_dir)
    gt_frames = read_tracking_frames(gt_dir)
    feature_cache = build_scene_feature_cache(input_frames, template_feature_mode)
    results: list[tuple[float, EvaluationResult]] = []

    with TemporaryDirectory() as temp_dir:
        heuristic_dir = Path(temp_dir) / "heuristic"
        generate_submission(input_dir, heuristic_dir, frames, config, verbose=False)
        heuristic_frames = read_tracking_frames(heuristic_dir)

        template_frames: dict[str, pd.DataFrame] = {}
        for target_name, heuristic_df in heuristic_frames.items():
            template_names = choose_template_names(
                target_name,
                input_frames,
                leave_one_out,
                template_count=template_count,
                feature_mode=template_feature_mode,
                feature_cache=feature_cache,
            )
            template_frames[target_name] = build_template_prediction(
                target_name=target_name,
                template_names=template_names,
                input_frames=input_frames,
                gt_frames=gt_frames,
                heuristic_df=heuristic_df,
            )

        for template_weight in template_weights:
            scores = []
            for target_name, heuristic_df in heuristic_frames.items():
                prediction_df = blend_predictions(
                    heuristic_df,
                    template_frames[target_name],
                    template_weight,
                )
                scores.append(compute_scene_score(target_name, prediction_df, gt_frames[target_name]))
            results.append((template_weight, EvaluationResult(scores=scores)))

    return sorted(
        results,
        key=lambda item: item[1].overall_average_error
        if item[1].overall_average_error is not None
        else float("inf"),
    )


def evaluate_template_blend_from_library(
    input_dir: Path,
    gt_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    config: PredictionConfig,
    template_weights: list[float],
    template_count: int = 1,
    template_feature_mode: str = "position",
    frames: int = PREDICT_FRAMES,
) -> list[tuple[float, EvaluationResult]]:
    input_frames = read_tracking_frames(input_dir)
    gt_frames = read_tracking_frames(gt_dir)
    template_input_frames = read_tracking_frames(template_input_dir)
    template_gt_frames = read_tracking_frames(template_gt_dir)
    input_feature_cache = build_scene_feature_cache(input_frames, template_feature_mode)
    template_feature_cache = build_scene_feature_cache(template_input_frames, template_feature_mode)
    results: list[tuple[float, EvaluationResult]] = []

    with TemporaryDirectory() as temp_dir:
        heuristic_dir = Path(temp_dir) / "heuristic"
        generate_submission(input_dir, heuristic_dir, frames, config, verbose=False)
        heuristic_frames = read_tracking_frames(heuristic_dir)

        template_frames: dict[str, pd.DataFrame] = {}
        for target_name, heuristic_df in heuristic_frames.items():
            template_names = choose_template_names_from_library(
                target_name=target_name,
                target_df=input_frames[target_name],
                template_input_frames=template_input_frames,
                exclude_matching_name=True,
                template_count=template_count,
                feature_mode=template_feature_mode,
                target_feature=input_feature_cache[target_name],
                template_feature_cache=template_feature_cache,
            )
            template_frames[target_name] = build_template_prediction_from_library(
                target_input=input_frames[target_name],
                template_names=template_names,
                template_input_frames=template_input_frames,
                template_gt_frames=template_gt_frames,
                heuristic_df=heuristic_df,
            )

        for template_weight in template_weights:
            scores = []
            for target_name, heuristic_df in heuristic_frames.items():
                prediction_df = blend_predictions(
                    heuristic_df,
                    template_frames[target_name],
                    template_weight,
                )
                scores.append(compute_scene_score(target_name, prediction_df, gt_frames[target_name]))
            results.append((template_weight, EvaluationResult(scores=scores)))

    return sorted(
        results,
        key=lambda item: item[1].overall_average_error
        if item[1].overall_average_error is not None
        else float("inf"),
    )


def evaluate_template_blend_pairs_from_library(
    input_dir: Path,
    gt_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    config: PredictionConfig,
    template_weight_pairs: list[tuple[float, float]],
    template_count: int = 1,
    template_feature_mode: str = "position",
    frames: int = PREDICT_FRAMES,
) -> list[tuple[tuple[float, float], EvaluationResult]]:
    input_frames = read_tracking_frames(input_dir)
    gt_frames = read_tracking_frames(gt_dir)
    template_input_frames = read_tracking_frames(template_input_dir)
    template_gt_frames = read_tracking_frames(template_gt_dir)
    input_feature_cache = build_scene_feature_cache(input_frames, template_feature_mode)
    template_feature_cache = build_scene_feature_cache(template_input_frames, template_feature_mode)
    results: list[tuple[tuple[float, float], EvaluationResult]] = []

    with TemporaryDirectory() as temp_dir:
        heuristic_dir = Path(temp_dir) / "heuristic"
        generate_submission(input_dir, heuristic_dir, frames, config, verbose=False)
        heuristic_frames = read_tracking_frames(heuristic_dir)

        template_frames: dict[str, pd.DataFrame] = {}
        for target_name, heuristic_df in heuristic_frames.items():
            template_names = choose_template_names_from_library(
                target_name=target_name,
                target_df=input_frames[target_name],
                template_input_frames=template_input_frames,
                exclude_matching_name=True,
                template_count=template_count,
                feature_mode=template_feature_mode,
                target_feature=input_feature_cache[target_name],
                template_feature_cache=template_feature_cache,
            )
            template_frames[target_name] = build_template_prediction_from_library(
                target_input=input_frames[target_name],
                template_names=template_names,
                template_input_frames=template_input_frames,
                template_gt_frames=template_gt_frames,
                heuristic_df=heuristic_df,
            )

        for ball_weight, player_weight in template_weight_pairs:
            scores = []
            for target_name, heuristic_df in heuristic_frames.items():
                prediction_df = blend_predictions(
                    heuristic_df,
                    template_frames[target_name],
                    template_weight=player_weight,
                    ball_template_weight=ball_weight,
                    player_template_weight=player_weight,
                )
                scores.append(compute_scene_score(target_name, prediction_df, gt_frames[target_name]))
            results.append(((ball_weight, player_weight), EvaluationResult(scores=scores)))

    return sorted(
        results,
        key=lambda item: item[1].overall_average_error
        if item[1].overall_average_error is not None
        else float("inf"),
    )


def build_template_report(
    input_dir: Path,
    gt_dir: Path,
    results: list[tuple[float, EvaluationResult]],
    leave_one_out: bool,
    template_count: int = 1,
    template_feature_mode: str = "position",
) -> str:
    lines = [
        "# Template Blend Experiment Report",
        "",
        f"- Input directory: `{input_dir}`",
        f"- Ground-truth directory: `{gt_dir}`",
        f"- Leave one out: {'yes' if leave_one_out else 'no'}",
        f"- Template count: {template_count}",
        f"- Template feature mode: `{template_feature_mode}`",
        f"- Evaluated template weights: {len(results)}",
        "",
    ]

    if not results:
        lines.append("No results were produced.")
        lines.append("")
        return "\n".join(lines)

    best_weight, best_evaluation = results[0]
    lines.extend(
        [
            "## Best Result",
            "",
            f"- Template weight: `{best_weight:.2f}`",
            f"- Overall average error: `{best_evaluation.overall_average_error:.4f}`",
            "",
            "| Weight | Overall Average Error | Endpoint Error |",
            "| ---: | ---: | ---: |",
        ]
    )

    for weight, evaluation in results:
        endpoint_error = float(np.mean([score.endpoint_error for score in evaluation.scores]))
        lines.append(
            f"| {weight:.2f} | {evaluation.overall_average_error:.4f} | "
            f"{endpoint_error:.4f} |"
        )

    lines.extend(["", "## Best Scene Scores", "", "| File | Average Error | Endpoint Error |"])
    lines.append("| --- | ---: | ---: |")
    for score in best_evaluation.scores:
        lines.append(f"| `{score.filename}` | {score.average_error:.4f} | {score.endpoint_error:.4f} |")

    lines.append("")
    return "\n".join(lines)


def build_template_library_report(
    input_dir: Path,
    gt_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    results: list[tuple[float, EvaluationResult]],
    template_count: int = 1,
    template_feature_mode: str = "position",
) -> str:
    lines = [
        "# Template Library Experiment Report",
        "",
        f"- Input directory: `{input_dir}`",
        f"- Ground-truth directory: `{gt_dir}`",
        f"- Template input directory: `{template_input_dir}`",
        f"- Template ground-truth directory: `{template_gt_dir}`",
        f"- Template count: {template_count}",
        f"- Template feature mode: `{template_feature_mode}`",
        f"- Evaluated template weights: {len(results)}",
        "",
    ]

    if not results:
        lines.append("No results were produced.")
        lines.append("")
        return "\n".join(lines)

    best_weight, best_evaluation = results[0]
    lines.extend(
        [
            "## Best Result",
            "",
            f"- Template weight: `{best_weight:.2f}`",
            f"- Overall average error: `{best_evaluation.overall_average_error:.4f}`",
            "",
            "| Weight | Overall Average Error | Endpoint Error |",
            "| ---: | ---: | ---: |",
        ]
    )

    for weight, evaluation in results:
        endpoint_error = float(np.mean([score.endpoint_error for score in evaluation.scores]))
        lines.append(
            f"| {weight:.2f} | {evaluation.overall_average_error:.4f} | "
            f"{endpoint_error:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_template_pair_library_report(
    input_dir: Path,
    gt_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    results: list[tuple[tuple[float, float], EvaluationResult]],
    template_count: int = 1,
    template_feature_mode: str = "position",
) -> str:
    lines = [
        "# Template Library Pair-Weight Experiment Report",
        "",
        f"- Input directory: `{input_dir}`",
        f"- Ground-truth directory: `{gt_dir}`",
        f"- Template input directory: `{template_input_dir}`",
        f"- Template ground-truth directory: `{template_gt_dir}`",
        f"- Template count: {template_count}",
        f"- Template feature mode: `{template_feature_mode}`",
        f"- Evaluated weight pairs: {len(results)}",
        "",
    ]

    if not results:
        lines.append("No results were produced.")
        lines.append("")
        return "\n".join(lines)

    (best_ball_weight, best_player_weight), best_evaluation = results[0]
    lines.extend(
        [
            "## Best Result",
            "",
            f"- Ball template weight: `{best_ball_weight:.2f}`",
            f"- Player template weight: `{best_player_weight:.2f}`",
            f"- Overall average error: `{best_evaluation.overall_average_error:.4f}`",
            "",
            "| Ball Weight | Player Weight | Overall Average Error | Endpoint Error |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )

    for (ball_weight, player_weight), evaluation in results:
        endpoint_error = float(np.mean([score.endpoint_error for score in evaluation.scores]))
        lines.append(
            f"| {ball_weight:.2f} | {player_weight:.2f} | "
            f"{evaluation.overall_average_error:.4f} | {endpoint_error:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)
