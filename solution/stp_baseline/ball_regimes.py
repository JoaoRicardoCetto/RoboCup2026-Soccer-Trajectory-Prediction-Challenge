from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import BALL_X_LIMIT, BALL_Y_LIMIT


REGIME_NAMES = (
    "slow",
    "fast_goal",
    "fast_other",
    "boundary",
    "default",
)


@dataclass(frozen=True)
class BallRegime:
    name: str
    speed: float
    goal_alignment: float
    boundary_margin: float


def _safe_direction(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-6:
        return np.zeros(2, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def classify_ball_regime(input_df: pd.DataFrame) -> BallRegime:
    values = input_df[["b_x", "b_y"]].tail(8).to_numpy(dtype=np.float32)
    if len(values) < 2:
        return BallRegime("default", 0.0, 0.0, min(BALL_X_LIMIT, BALL_Y_LIMIT))

    deltas = np.diff(values, axis=0)
    recent_velocity = (
        np.mean(deltas[-3:], axis=0)
        if len(deltas) >= 3
        else deltas[-1]
    )
    speed = float(np.linalg.norm(recent_velocity))
    position = values[-1]
    goal_vectors = (
        np.array([BALL_X_LIMIT - position[0], -position[1]], dtype=np.float32),
        np.array([-BALL_X_LIMIT - position[0], -position[1]], dtype=np.float32),
    )
    velocity_direction = _safe_direction(recent_velocity)
    goal_alignment = max(
        float(np.dot(velocity_direction, _safe_direction(goal_vector)))
        for goal_vector in goal_vectors
    )
    boundary_margin = float(
        min(
            BALL_X_LIMIT - position[0],
            position[0] + BALL_X_LIMIT,
            BALL_Y_LIMIT - position[1],
            position[1] + BALL_Y_LIMIT,
        )
    )

    if boundary_margin < 4.0:
        name = "boundary"
    elif speed < 0.25:
        name = "slow"
    elif speed >= 0.75 and goal_alignment > 0.45:
        name = "fast_goal"
    elif speed >= 0.75:
        name = "fast_other"
    else:
        name = "default"

    return BallRegime(
        name=name,
        speed=speed,
        goal_alignment=goal_alignment,
        boundary_margin=boundary_margin,
    )


def regime_counts(input_frames: dict[str, pd.DataFrame]) -> dict[str, int]:
    counts = {name: 0 for name in REGIME_NAMES}
    for frame in input_frames.values():
        counts[classify_ball_regime(frame).name] += 1
    return counts
