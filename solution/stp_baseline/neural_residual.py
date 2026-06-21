from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .config import PredictionConfig
from .constants import BALL_X_LIMIT, BALL_Y_LIMIT, PLAYER_X_LIMIT, PLAYER_Y_LIMIT, PREDICT_FRAMES
from .evaluation import EvaluationResult, compute_scene_score, read_tracking_frames
from .schema import evaluated_columns
from .submission import generate_submission
from .templates import generate_template_blend_submission

RESIDUAL_FEATURE_MODES = (
    "standard",
    "motion_context",
    "ball_context",
    "ball_physics_context",
    "ball_regime_context",
)


@dataclass(frozen=True)
class ResidualDataset:
    names: list[str]
    features: np.ndarray
    residuals: np.ndarray | None
    base_frames: dict[str, pd.DataFrame]
    target_columns: list[str]


@dataclass(frozen=True)
class TrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


@dataclass(frozen=True)
class NeuralEvaluation:
    alpha: float
    evaluation: EvaluationResult


def residual_feature_modes() -> tuple[str, ...]:
    return RESIDUAL_FEATURE_MODES


def coordinate_scales(columns: list[str] | None = None) -> np.ndarray:
    if columns is None:
        columns = evaluated_columns()

    scales = []
    for column in columns:
        if column.endswith("_x"):
            scales.append(BALL_X_LIMIT if column.startswith("b_") else PLAYER_X_LIMIT)
        else:
            scales.append(BALL_Y_LIMIT if column.startswith("b_") else PLAYER_Y_LIMIT)
    return np.array(scales, dtype=np.float32)


def future_scales(
    frames: int = PREDICT_FRAMES,
    columns: list[str] | None = None,
) -> np.ndarray:
    return np.tile(coordinate_scales(columns), frames).astype(np.float32)


def normalized_history(input_df: pd.DataFrame, history_frames: int) -> np.ndarray:
    columns = evaluated_columns()
    scales = coordinate_scales()
    history = input_df[columns].tail(history_frames).to_numpy(dtype=np.float32)

    if len(history) < history_frames:
        first_row = history[:1]
        pad = np.repeat(first_row, history_frames - len(history), axis=0)
        history = np.vstack([pad, history])

    return (history / scales).reshape(-1)


def normalized_future(df: pd.DataFrame, frames: int = PREDICT_FRAMES) -> np.ndarray:
    columns = evaluated_columns()
    values = df[columns].head(frames).to_numpy(dtype=np.float32)
    return (values / coordinate_scales()).reshape(-1)


def recent_velocity(input_df: pd.DataFrame) -> np.ndarray:
    columns = evaluated_columns()
    scales = coordinate_scales(columns)
    values = input_df[columns].tail(2).to_numpy(dtype=np.float32)
    if len(values) < 2:
        return np.zeros(len(columns), dtype=np.float32)
    return ((values[-1] - values[-2]) / scales).astype(np.float32)


def recent_acceleration(input_df: pd.DataFrame) -> np.ndarray:
    columns = evaluated_columns()
    scales = coordinate_scales(columns)
    values = input_df[columns].tail(3).to_numpy(dtype=np.float32)
    if len(values) < 3:
        return np.zeros(len(columns), dtype=np.float32)
    previous_velocity = values[-2] - values[-3]
    current_velocity = values[-1] - values[-2]
    return ((current_velocity - previous_velocity) / scales).astype(np.float32)


def normalized_prediction_disagreement(
    base_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    columns = evaluated_columns()
    base_values = base_df[columns].head(frames).to_numpy(dtype=np.float32)
    heuristic_values = heuristic_df[columns].head(frames).to_numpy(dtype=np.float32)
    return ((base_values - heuristic_values) / coordinate_scales()).reshape(-1).astype(np.float32)


def disagreement_summary(
    base_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    columns = evaluated_columns()
    scales = coordinate_scales(columns)
    disagreement = (
        base_df[columns].head(frames).to_numpy(dtype=np.float32)
        - heuristic_df[columns].head(frames).to_numpy(dtype=np.float32)
    ) / scales
    pairs = disagreement.reshape(frames, -1, 2)
    distance = np.linalg.norm(pairs, axis=2)
    summary = np.stack(
        [
            distance.mean(axis=0),
            distance.max(axis=0),
            distance[-1],
        ],
        axis=1,
    )
    return summary.reshape(-1).astype(np.float32)


def ball_path_summary(df: pd.DataFrame, frames: int = PREDICT_FRAMES) -> np.ndarray:
    values = df[["b_x", "b_y"]].head(frames).to_numpy(dtype=np.float32)
    if len(values) == 0:
        return np.zeros(8, dtype=np.float32)

    deltas = np.diff(values, axis=0)
    step_lengths = np.linalg.norm(deltas, axis=1) if len(deltas) else np.zeros(0)
    total_length = float(np.sum(step_lengths))
    endpoint = values[-1]
    start = values[0]
    displacement = endpoint - start
    displacement_length = float(np.linalg.norm(displacement))
    final_step = deltas[-1] if len(deltas) else np.zeros(2, dtype=np.float32)
    directness = displacement_length / total_length if total_length > 1e-6 else 0.0
    goal_vector = np.array([BALL_X_LIMIT - endpoint[0], -endpoint[1]], dtype=np.float32)
    goal_distance = float(np.linalg.norm(goal_vector))

    return np.array(
        [
            displacement[0] / BALL_X_LIMIT,
            displacement[1] / BALL_Y_LIMIT,
            displacement_length / BALL_X_LIMIT,
            total_length / BALL_X_LIMIT,
            directness,
            final_step[0] / BALL_X_LIMIT,
            final_step[1] / BALL_Y_LIMIT,
            goal_distance / BALL_X_LIMIT,
        ],
        dtype=np.float32,
    )


def ball_recent_motion_summary(input_df: pd.DataFrame) -> np.ndarray:
    values = input_df[["b_x", "b_y"]].tail(6).to_numpy(dtype=np.float32)
    if len(values) < 2:
        return np.zeros(10, dtype=np.float32)

    deltas = np.diff(values, axis=0)
    current_velocity = deltas[-1]
    recent_velocity = (
        np.mean(deltas[-3:], axis=0)
        if len(deltas) >= 3
        else np.mean(deltas, axis=0)
    )
    previous_velocity = deltas[-2] if len(deltas) >= 2 else np.zeros(2, dtype=np.float32)
    acceleration = current_velocity - previous_velocity
    speed = float(np.linalg.norm(current_velocity))
    recent_speed = float(np.linalg.norm(recent_velocity))
    acceleration_norm = float(np.linalg.norm(acceleration))
    goal_vector = np.array([BALL_X_LIMIT - values[-1, 0], -values[-1, 1]], dtype=np.float32)
    goal_distance = float(np.linalg.norm(goal_vector))
    if speed > 1e-6 and goal_distance > 1e-6:
        goal_alignment = float(np.dot(current_velocity, goal_vector) / (speed * goal_distance))
    else:
        goal_alignment = 0.0

    return np.array(
        [
            current_velocity[0] / BALL_X_LIMIT,
            current_velocity[1] / BALL_Y_LIMIT,
            recent_velocity[0] / BALL_X_LIMIT,
            recent_velocity[1] / BALL_Y_LIMIT,
            acceleration[0] / BALL_X_LIMIT,
            acceleration[1] / BALL_Y_LIMIT,
            speed / 3.0,
            recent_speed / 3.0,
            acceleration_norm / 3.0,
            goal_alignment,
        ],
        dtype=np.float32,
    )


def ball_disagreement_summary(
    base_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    base_values = base_df[["b_x", "b_y"]].head(frames).to_numpy(dtype=np.float32)
    heuristic_values = heuristic_df[["b_x", "b_y"]].head(frames).to_numpy(dtype=np.float32)
    disagreement = base_values - heuristic_values
    normalized = disagreement / np.array([BALL_X_LIMIT, BALL_Y_LIMIT], dtype=np.float32)
    distances = np.linalg.norm(normalized, axis=1)
    endpoint = normalized[-1]
    mean_vector = np.mean(normalized, axis=0)
    return np.array(
        [
            mean_vector[0],
            mean_vector[1],
            float(np.mean(distances)),
            float(np.max(distances)),
            endpoint[0],
            endpoint[1],
            float(distances[-1]),
        ],
        dtype=np.float32,
    )


def ball_context_summary(
    input_df: pd.DataFrame,
    base_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    return np.concatenate(
        [
            ball_recent_motion_summary(input_df),
            ball_path_summary(base_df, frames),
            ball_path_summary(heuristic_df, frames),
            ball_disagreement_summary(base_df, heuristic_df, frames),
        ]
    ).astype(np.float32)


def simulate_ball_physics_path(
    input_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
    decay: float = 0.94,
    restitution: float = 0.70,
) -> np.ndarray:
    values = input_df[["b_x", "b_y"]].tail(2).to_numpy(dtype=np.float32)
    if len(values) == 0:
        return np.zeros((frames, 2), dtype=np.float32)
    position = values[-1].astype(np.float32)
    velocity = values[-1] - values[-2] if len(values) >= 2 else np.zeros(2, dtype=np.float32)
    path = []

    for _ in range(frames):
        position = position + velocity
        if position[0] > BALL_X_LIMIT:
            position[0] = BALL_X_LIMIT - (position[0] - BALL_X_LIMIT)
            velocity[0] = -velocity[0] * restitution
        elif position[0] < -BALL_X_LIMIT:
            position[0] = -BALL_X_LIMIT + (-BALL_X_LIMIT - position[0])
            velocity[0] = -velocity[0] * restitution

        if position[1] > BALL_Y_LIMIT:
            position[1] = BALL_Y_LIMIT - (position[1] - BALL_Y_LIMIT)
            velocity[1] = -velocity[1] * restitution
        elif position[1] < -BALL_Y_LIMIT:
            position[1] = -BALL_Y_LIMIT + (-BALL_Y_LIMIT - position[1])
            velocity[1] = -velocity[1] * restitution

        position[0] = np.clip(position[0], -BALL_X_LIMIT, BALL_X_LIMIT)
        position[1] = np.clip(position[1], -BALL_Y_LIMIT, BALL_Y_LIMIT)
        path.append(position.copy())
        velocity = velocity * decay

    return np.vstack(path).astype(np.float32)


def normalized_ball_path(path: np.ndarray) -> np.ndarray:
    return (path / np.array([BALL_X_LIMIT, BALL_Y_LIMIT], dtype=np.float32)).reshape(-1)


def ball_path_comparison_summary(reference_df: pd.DataFrame, candidate_path: np.ndarray) -> np.ndarray:
    reference = reference_df[["b_x", "b_y"]].head(len(candidate_path)).to_numpy(dtype=np.float32)
    delta = (reference - candidate_path) / np.array([BALL_X_LIMIT, BALL_Y_LIMIT], dtype=np.float32)
    distances = np.linalg.norm(delta, axis=1)
    return np.array(
        [
            float(np.mean(delta[:, 0])),
            float(np.mean(delta[:, 1])),
            float(np.mean(distances)),
            float(np.max(distances)),
            float(delta[-1, 0]),
            float(delta[-1, 1]),
            float(distances[-1]),
        ],
        dtype=np.float32,
    )


def ball_physics_scalar_summary(input_df: pd.DataFrame) -> np.ndarray:
    values = input_df[["b_x", "b_y"]].tail(8).to_numpy(dtype=np.float32)
    if len(values) < 2:
        return np.zeros(12, dtype=np.float32)

    deltas = np.diff(values, axis=0)
    speeds = np.linalg.norm(deltas, axis=1)
    current_velocity = deltas[-1]
    previous_velocity = deltas[-2] if len(deltas) >= 2 else np.zeros(2, dtype=np.float32)
    acceleration = current_velocity - previous_velocity
    current_speed = float(np.linalg.norm(current_velocity))
    previous_speed = float(np.linalg.norm(previous_velocity))
    observed_decay = current_speed / previous_speed if previous_speed > 1e-6 else 1.0
    goal_vector = np.array([BALL_X_LIMIT - values[-1, 0], -values[-1, 1]], dtype=np.float32)
    goal_distance = float(np.linalg.norm(goal_vector))
    goal_alignment = (
        float(np.dot(current_velocity, goal_vector) / (current_speed * goal_distance))
        if current_speed > 1e-6 and goal_distance > 1e-6
        else 0.0
    )
    boundary_margin_x = min(BALL_X_LIMIT - values[-1, 0], values[-1, 0] + BALL_X_LIMIT)
    boundary_margin_y = min(BALL_Y_LIMIT - values[-1, 1], values[-1, 1] + BALL_Y_LIMIT)

    return np.array(
        [
            current_velocity[0] / BALL_X_LIMIT,
            current_velocity[1] / BALL_Y_LIMIT,
            acceleration[0] / BALL_X_LIMIT,
            acceleration[1] / BALL_Y_LIMIT,
            current_speed / 3.0,
            previous_speed / 3.0,
            float(np.mean(speeds)) / 3.0,
            float(np.std(speeds)) / 3.0,
            observed_decay,
            goal_alignment,
            boundary_margin_x / BALL_X_LIMIT,
            boundary_margin_y / BALL_Y_LIMIT,
        ],
        dtype=np.float32,
    )


def ball_physics_context_summary(
    input_df: pd.DataFrame,
    base_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    decays = (0.88, 0.94, 0.97, 1.00)
    physics_paths = [
        simulate_ball_physics_path(input_df, frames=frames, decay=decay)
        for decay in decays
    ]
    values: list[np.ndarray] = [ball_physics_scalar_summary(input_df)]
    for path in physics_paths:
        values.extend(
            [
                normalized_ball_path(path),
                ball_path_comparison_summary(base_df, path),
                ball_path_comparison_summary(heuristic_df, path),
            ]
        )
    return np.concatenate(values).astype(np.float32)


def one_hot_bucket(value: float, thresholds: tuple[float, ...]) -> np.ndarray:
    bucket = 0
    for threshold in thresholds:
        if value >= threshold:
            bucket += 1
    result = np.zeros(len(thresholds) + 1, dtype=np.float32)
    result[bucket] = 1.0
    return result


def safe_direction(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return np.zeros(2, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def ball_regime_context_summary(
    input_df: pd.DataFrame,
    base_df: pd.DataFrame,
    heuristic_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    values = input_df[["b_x", "b_y"]].tail(8).to_numpy(dtype=np.float32)
    if len(values) < 2:
        return np.zeros(50, dtype=np.float32)

    deltas = np.diff(values, axis=0)
    current_velocity = deltas[-1]
    previous_velocity = deltas[-2] if len(deltas) >= 2 else np.zeros(2, dtype=np.float32)
    mean_velocity = (
        np.mean(deltas[-4:], axis=0)
        if len(deltas) >= 4
        else np.mean(deltas, axis=0)
    )
    acceleration = current_velocity - previous_velocity
    current_speed = float(np.linalg.norm(current_velocity))
    previous_speed = float(np.linalg.norm(previous_velocity))
    mean_speed = float(np.linalg.norm(mean_velocity))
    acceleration_norm = float(np.linalg.norm(acceleration))
    speed_delta = current_speed - previous_speed
    decay = current_speed / previous_speed if previous_speed > 1e-6 else 1.0

    position = values[-1]
    goal_vector = np.array([BALL_X_LIMIT - position[0], -position[1]], dtype=np.float32)
    own_goal_vector = np.array([-BALL_X_LIMIT - position[0], -position[1]], dtype=np.float32)
    goal_distance = float(np.linalg.norm(goal_vector))
    own_goal_distance = float(np.linalg.norm(own_goal_vector))
    velocity_direction = safe_direction(current_velocity)
    goal_direction = safe_direction(goal_vector)
    goal_alignment = (
        float(np.dot(velocity_direction, goal_direction))
        if current_speed > 1e-6 and goal_distance > 1e-6
        else 0.0
    )

    boundary_margin_x = min(BALL_X_LIMIT - position[0], position[0] + BALL_X_LIMIT)
    boundary_margin_y = min(BALL_Y_LIMIT - position[1], position[1] + BALL_Y_LIMIT)
    near_x_boundary = 1.0 if boundary_margin_x < 5.0 else 0.0
    near_y_boundary = 1.0 if boundary_margin_y < 4.0 else 0.0
    moving_to_goal = 1.0 if goal_alignment > 0.35 else 0.0
    moving_away_from_goal = 1.0 if goal_alignment < -0.35 else 0.0
    accelerating = 1.0 if speed_delta > 0.08 else 0.0
    decelerating = 1.0 if speed_delta < -0.08 else 0.0

    base_path = base_df[["b_x", "b_y"]].head(frames).to_numpy(dtype=np.float32)
    heuristic_path = heuristic_df[["b_x", "b_y"]].head(frames).to_numpy(dtype=np.float32)
    physics_path = simulate_ball_physics_path(input_df, frames=frames, decay=0.94)
    base_mid = base_path[10:20]
    heuristic_mid = heuristic_path[10:20]
    physics_mid = physics_path[10:20]
    mid_disagreement = (base_mid - heuristic_mid) / np.array(
        [BALL_X_LIMIT, BALL_Y_LIMIT], dtype=np.float32
    )
    mid_physics_delta = (base_mid - physics_mid) / np.array(
        [BALL_X_LIMIT, BALL_Y_LIMIT], dtype=np.float32
    )
    mid_disagreement_distance = np.linalg.norm(mid_disagreement, axis=1)
    mid_physics_distance = np.linalg.norm(mid_physics_delta, axis=1)

    base_summary = ball_path_summary(base_df, frames)
    heuristic_summary = ball_path_summary(heuristic_df, frames)
    physics_comparison = ball_path_comparison_summary(base_df, physics_path)

    scalars = np.array(
        [
            current_velocity[0] / BALL_X_LIMIT,
            current_velocity[1] / BALL_Y_LIMIT,
            mean_velocity[0] / BALL_X_LIMIT,
            mean_velocity[1] / BALL_Y_LIMIT,
            acceleration[0] / BALL_X_LIMIT,
            acceleration[1] / BALL_Y_LIMIT,
            current_speed / 3.0,
            previous_speed / 3.0,
            mean_speed / 3.0,
            acceleration_norm / 3.0,
            speed_delta / 3.0,
            decay,
            goal_alignment,
            goal_distance / BALL_X_LIMIT,
            own_goal_distance / BALL_X_LIMIT,
            boundary_margin_x / BALL_X_LIMIT,
            boundary_margin_y / BALL_Y_LIMIT,
            near_x_boundary,
            near_y_boundary,
            moving_to_goal,
            moving_away_from_goal,
            accelerating,
            decelerating,
            float(np.mean(mid_disagreement[:, 0])),
            float(np.mean(mid_disagreement[:, 1])),
            float(np.mean(mid_disagreement_distance)),
            float(np.max(mid_disagreement_distance)),
            float(np.mean(mid_physics_delta[:, 0])),
            float(np.mean(mid_physics_delta[:, 1])),
            float(np.mean(mid_physics_distance)),
            float(np.max(mid_physics_distance)),
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [
            scalars,
            one_hot_bucket(current_speed, (0.25, 0.75, 1.50, 2.50)),
            one_hot_bucket(abs(goal_alignment), (0.25, 0.55, 0.80)),
            base_summary[:3] - heuristic_summary[:3],
            physics_comparison,
        ]
    ).astype(np.float32)


def build_feature_vector(
    input_df: pd.DataFrame,
    base_df: pd.DataFrame,
    history_frames: int,
    frames: int = PREDICT_FRAMES,
    feature_mode: str = "standard",
    heuristic_df: pd.DataFrame | None = None,
) -> np.ndarray:
    if feature_mode not in RESIDUAL_FEATURE_MODES:
        raise ValueError(f"Unknown residual feature mode: {feature_mode}")

    values = [
        normalized_history(input_df, history_frames),
        normalized_future(base_df, frames),
    ]
    if feature_mode in (
        "motion_context",
        "ball_context",
        "ball_physics_context",
        "ball_regime_context",
    ):
        if heuristic_df is None:
            raise ValueError(f"{feature_mode} features require heuristic predictions.")
        values.extend(
            [
                normalized_prediction_disagreement(base_df, heuristic_df, frames),
                recent_velocity(input_df),
                recent_acceleration(input_df),
                disagreement_summary(base_df, heuristic_df, frames),
            ]
        )
    if feature_mode in ("ball_context", "ball_physics_context", "ball_regime_context"):
        values.append(ball_context_summary(input_df, base_df, heuristic_df, frames))
    if feature_mode in ("ball_physics_context", "ball_regime_context"):
        values.append(ball_physics_context_summary(input_df, base_df, heuristic_df, frames))
    if feature_mode == "ball_regime_context":
        values.append(ball_regime_context_summary(input_df, base_df, heuristic_df, frames))
    return np.concatenate(values).astype(np.float32)


def build_residual_vector(
    gt_df: pd.DataFrame,
    base_df: pd.DataFrame,
    target_columns: list[str],
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    gt_values = gt_df[target_columns].head(frames).to_numpy(dtype=np.float32)
    base_values = base_df[target_columns].head(frames).to_numpy(dtype=np.float32)
    return (
        (gt_values - base_values) / coordinate_scales(target_columns)
    ).reshape(-1).astype(np.float32)


def generate_base_predictions(
    input_dir: Path,
    template_input_dir: Path,
    template_gt_dir: Path,
    output_dir: Path,
    config: PredictionConfig,
    template_weight: float,
    template_count: int,
    ball_template_weight: float,
    player_template_weight: float,
    template_feature_mode: str,
    leave_one_out: bool,
    frames: int = PREDICT_FRAMES,
) -> dict[str, pd.DataFrame]:
    generate_template_blend_submission(
        input_dir=input_dir,
        template_input_dir=template_input_dir,
        template_gt_dir=template_gt_dir,
        output_dir=output_dir,
        config=config,
        template_weight=template_weight,
        template_count=template_count,
        ball_template_weight=ball_template_weight,
        player_template_weight=player_template_weight,
        template_feature_mode=template_feature_mode,
        leave_one_out=leave_one_out,
        frames=frames,
        verbose=False,
    )
    return read_tracking_frames(output_dir)


def generate_heuristic_predictions(
    input_dir: Path,
    output_dir: Path,
    config: PredictionConfig,
    frames: int = PREDICT_FRAMES,
) -> dict[str, pd.DataFrame]:
    generate_submission(input_dir, output_dir, frames, config, verbose=False)
    return read_tracking_frames(output_dir)


def build_residual_dataset(
    input_dir: Path,
    base_dir: Path,
    gt_dir: Path | None,
    history_frames: int,
    target_columns: list[str] | None = None,
    frames: int = PREDICT_FRAMES,
    feature_mode: str = "standard",
    heuristic_dir: Path | None = None,
) -> ResidualDataset:
    if target_columns is None:
        target_columns = evaluated_columns()

    input_frames = read_tracking_frames(input_dir)
    base_frames = read_tracking_frames(base_dir)
    heuristic_frames = read_tracking_frames(heuristic_dir) if heuristic_dir is not None else None
    gt_frames = read_tracking_frames(gt_dir) if gt_dir is not None else None
    names = sorted(input_frames)

    features = []
    residuals = []
    for name in names:
        features.append(
            build_feature_vector(
                input_frames[name],
                base_frames[name],
                history_frames,
                frames,
                feature_mode=feature_mode,
                heuristic_df=heuristic_frames[name] if heuristic_frames is not None else None,
            )
        )
        if gt_frames is not None:
            residuals.append(
                build_residual_vector(
                    gt_frames[name],
                    base_frames[name],
                    target_columns=target_columns,
                    frames=frames,
                )
            )

    residual_array = np.vstack(residuals).astype(np.float32) if residuals else None
    return ResidualDataset(
        names=names,
        features=np.vstack(features).astype(np.float32),
        residuals=residual_array,
        base_frames=base_frames,
        target_columns=target_columns,
    )


class ResidualMLP:
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        rng: np.random.Generator,
    ) -> None:
        self.input_mean = np.zeros(input_size, dtype=np.float32)
        self.input_std = np.ones(input_size, dtype=np.float32)
        self.w1 = (rng.normal(0.0, np.sqrt(2.0 / input_size), (input_size, hidden_size))).astype(
            np.float32
        )
        self.b1 = np.zeros(hidden_size, dtype=np.float32)
        self.w2 = (rng.normal(0.0, np.sqrt(2.0 / hidden_size), (hidden_size, output_size))).astype(
            np.float32
        )
        self.b2 = np.zeros(output_size, dtype=np.float32)

    def fit_standardizer(self, features: np.ndarray) -> None:
        self.input_mean = features.mean(axis=0).astype(np.float32)
        std = features.std(axis=0).astype(np.float32)
        self.input_std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    def normalize(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.input_mean) / self.input_std).astype(np.float32)

    def forward(self, normalized_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden_pre = normalized_features @ self.w1 + self.b1
        hidden = np.tanh(hidden_pre)
        output = hidden @ self.w2 + self.b2
        return hidden, output

    def predict(self, features: np.ndarray) -> np.ndarray:
        _, output = self.forward(self.normalize(features))
        return output.astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "input_mean": self.input_mean,
            "input_std": self.input_std,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "ResidualMLP":
        model = cls.__new__(cls)
        model.input_mean = state["input_mean"].astype(np.float32)
        model.input_std = state["input_std"].astype(np.float32)
        model.w1 = state["w1"].astype(np.float32)
        model.b1 = state["b1"].astype(np.float32)
        model.w2 = state["w2"].astype(np.float32)
        model.b2 = state["b2"].astype(np.float32)
        return model


def mse_loss(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2))


def train_residual_mlp(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    hidden_size: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    patience: int | None = None,
) -> tuple[ResidualMLP, TrainingHistory]:
    rng = np.random.default_rng(seed)
    model = ResidualMLP(
        input_size=train_features.shape[1],
        hidden_size=hidden_size,
        output_size=train_targets.shape[1],
        rng=rng,
    )
    model.fit_standardizer(train_features)

    x_train = model.normalize(train_features)
    x_validation = model.normalize(validation_features)

    params = [model.w1, model.b1, model.w2, model.b2]
    first_moments = [np.zeros_like(param) for param in params]
    second_moments = [np.zeros_like(param) for param in params]
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    step = 0
    best_validation_loss = float("inf")
    best_state = model.state_dict()
    best_epoch = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            x_batch = x_train[batch_indices]
            y_batch = train_targets[batch_indices]

            hidden, prediction = model.forward(x_batch)
            error = (prediction - y_batch) * (2.0 / y_batch.size)

            grad_w2 = hidden.T @ error + weight_decay * model.w2
            grad_b2 = error.sum(axis=0)
            grad_hidden = (error @ model.w2.T) * (1.0 - hidden**2)
            grad_w1 = x_batch.T @ grad_hidden + weight_decay * model.w1
            grad_b1 = grad_hidden.sum(axis=0)
            grads = [grad_w1, grad_b1, grad_w2, grad_b2]

            step += 1
            for idx, (param, grad) in enumerate(zip(params, grads)):
                first_moments[idx] = beta1 * first_moments[idx] + (1.0 - beta1) * grad
                second_moments[idx] = beta2 * second_moments[idx] + (1.0 - beta2) * (grad**2)
                first_hat = first_moments[idx] / (1.0 - beta1**step)
                second_hat = second_moments[idx] / (1.0 - beta2**step)
                param -= learning_rate * first_hat / (np.sqrt(second_hat) + epsilon)

        train_prediction = model.forward(x_train)[1]
        validation_prediction = model.forward(x_validation)[1]
        train_loss = mse_loss(train_prediction, train_targets)
        validation_loss = mse_loss(validation_prediction, validation_targets)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {key: value.copy() for key, value in model.state_dict().items()}
            best_epoch = epoch
        elif patience is not None and patience > 0 and epoch - best_epoch >= patience:
            break

    return ResidualMLP.from_state_dict(best_state), TrainingHistory(
        train_loss=train_losses,
        validation_loss=validation_losses,
        best_epoch=best_epoch,
    )


def residuals_to_frames(
    dataset: ResidualDataset,
    predicted_residuals: np.ndarray,
    alpha: float,
    target_columns: list[str] | None = None,
    frames: int = PREDICT_FRAMES,
) -> dict[str, pd.DataFrame]:
    if target_columns is None:
        target_columns = dataset.target_columns

    scales = future_scales(frames, target_columns)
    outputs: dict[str, pd.DataFrame] = {}

    for row_idx, name in enumerate(dataset.names):
        base_df = dataset.base_frames[name].copy()
        correction = (predicted_residuals[row_idx] * scales * alpha).reshape(
            frames,
            len(target_columns),
        )
        values = base_df[target_columns].head(frames).to_numpy(dtype=np.float32) + correction

        for column_idx, column in enumerate(target_columns):
            limit = BALL_X_LIMIT if column.startswith("b_") and column.endswith("_x") else None
            if column.startswith("b_") and column.endswith("_y"):
                limit = BALL_Y_LIMIT
            if not column.startswith("b_") and column.endswith("_x"):
                limit = PLAYER_X_LIMIT
            if not column.startswith("b_") and column.endswith("_y"):
                limit = PLAYER_Y_LIMIT
            if limit is not None:
                values[:, column_idx] = np.clip(values[:, column_idx], -limit, limit)
            base_df[column] = np.round(values[:, column_idx], 4)

        outputs[name] = base_df

    return outputs


def evaluate_neural_predictions(
    dataset: ResidualDataset,
    predicted_residuals: np.ndarray,
    gt_dir: Path,
    alphas: list[float],
    target_columns: list[str] | None = None,
    frames: int = PREDICT_FRAMES,
) -> list[NeuralEvaluation]:
    gt_frames = read_tracking_frames(gt_dir)
    results = []
    for alpha in alphas:
        prediction_frames = residuals_to_frames(
            dataset,
            predicted_residuals,
            alpha,
            target_columns=target_columns,
            frames=frames,
        )
        scores = [
            compute_scene_score(name, prediction_frames[name], gt_frames[name])
            for name in dataset.names
        ]
        results.append(NeuralEvaluation(alpha=alpha, evaluation=EvaluationResult(scores=scores)))
    return sorted(
        results,
        key=lambda result: result.evaluation.overall_average_error
        if result.evaluation.overall_average_error is not None
        else float("inf"),
    )


def write_prediction_frames(frames_by_name: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames_by_name.items():
        frame.to_csv(output_dir / name)


def save_model(
    model: ResidualMLP,
    path: Path,
    history_frames: int,
    alpha: float,
    metadata: dict[str, str],
    target_columns: list[str] | None = None,
) -> None:
    if target_columns is None:
        target_columns = evaluated_columns()

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **model.state_dict(),
        history_frames=np.array([history_frames], dtype=np.int32),
        alpha=np.array([alpha], dtype=np.float32),
        target_columns=np.array(target_columns),
        metadata_keys=np.array(list(metadata.keys())),
        metadata_values=np.array(list(metadata.values())),
    )


def load_model(path: Path) -> tuple[ResidualMLP, int, float, dict[str, str]]:
    loaded = np.load(path, allow_pickle=False)
    state = {
        "input_mean": loaded["input_mean"],
        "input_std": loaded["input_std"],
        "w1": loaded["w1"],
        "b1": loaded["b1"],
        "w2": loaded["w2"],
        "b2": loaded["b2"],
    }
    metadata = {
        str(key): str(value)
        for key, value in zip(loaded["metadata_keys"], loaded["metadata_values"])
    }
    if "target_columns" in loaded.files:
        metadata["target_columns"] = ",".join(str(column) for column in loaded["target_columns"])
    else:
        metadata["target_columns"] = ",".join(evaluated_columns())
    metadata.setdefault("residual_feature_mode", "standard")
    return (
        ResidualMLP.from_state_dict(state),
        int(loaded["history_frames"][0]),
        float(loaded["alpha"][0]),
        metadata,
    )


def build_neural_report(
    baseline_error: float,
    history: TrainingHistory,
    evaluations: list[NeuralEvaluation],
    model_path: Path,
) -> str:
    lines = [
        "# Neural Residual Experiment Report",
        "",
        f"- Model path: `{model_path}`",
        f"- Baseline validation error: `{baseline_error:.4f}`",
        f"- Best validation-loss epoch: `{history.best_epoch}`",
        f"- Final train loss: `{history.train_loss[-1]:.6f}`",
        f"- Final validation loss: `{history.validation_loss[-1]:.6f}`",
        "",
        "| Alpha | Overall Average Error | Endpoint Error |",
        "| ---: | ---: | ---: |",
    ]
    for result in evaluations:
        endpoint_error = float(np.mean([score.endpoint_error for score in result.evaluation.scores]))
        lines.append(
            f"| {result.alpha:.2f} | {result.evaluation.overall_average_error:.4f} | "
            f"{endpoint_error:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)
