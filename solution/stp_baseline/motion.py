from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import BALL_X_LIMIT, BALL_Y_LIMIT, PLAYER_X_LIMIT, PLAYER_Y_LIMIT
from .hints import PredictionHint
from .math_utils import decayed_factor, limit_vector, smoothstep, weighted_average


def estimate_velocity(df: pd.DataFrame, prefix: str, window: int = 8) -> tuple[float, float]:
    x_col = f"{prefix}_x"
    y_col = f"{prefix}_y"
    vx_col = f"{prefix}_vx"
    vy_col = f"{prefix}_vy"

    recent_positions = df[[x_col, y_col]].tail(window + 1).astype(float).to_numpy()
    if len(recent_positions) >= 2:
        position_velocity = (
            recent_positions[-1] - recent_positions[0]
        ) / max(len(recent_positions) - 1, 1)
    else:
        position_velocity = np.array([0.0, 0.0])

    if vx_col in df.columns and vy_col in df.columns:
        recent_velocity = df[[vx_col, vy_col]].tail(window).astype(float).to_numpy()
        explicit_velocity = weighted_average(recent_velocity)
        if prefix == "b":
            velocity = 0.65 * explicit_velocity + 0.35 * position_velocity
        else:
            velocity = 0.50 * explicit_velocity + 0.50 * position_velocity
    else:
        velocity = position_velocity

    max_speed = 3.0 if prefix == "b" else 1.2
    vx, vy = limit_vector(float(velocity[0]), float(velocity[1]), max_speed)
    return vx, vy


def predict_positions(
    df: pd.DataFrame,
    prefix: str,
    frames: int,
    hint: PredictionHint,
) -> list[tuple[float, float]]:
    last_x = float(df[f"{prefix}_x"].iloc[-1])
    last_y = float(df[f"{prefix}_y"].iloc[-1])
    vx, vy = estimate_velocity(df, prefix)
    positions: list[tuple[float, float]] = []

    for step in range(1, frames + 1):
        ratio = step / frames
        if prefix == "b":
            factor = decayed_factor(step, 0.94)
            x = last_x + vx * factor
            y = last_y + vy * factor
            target_weight = smoothstep(ratio)
            x = (1.0 - target_weight) * x + target_weight * hint.ball_target_x
            y = (1.0 - target_weight) * y + target_weight * hint.ball_target_y
            x = float(np.clip(x, -BALL_X_LIMIT, BALL_X_LIMIT))
            y = float(np.clip(y, -BALL_Y_LIMIT, BALL_Y_LIMIT))
        else:
            factor = decayed_factor(step, 0.98)
            x = last_x + vx * factor
            y = last_y + vy * factor

            if prefix == hint.focus_player:
                focus_weight = 0.35 * smoothstep(ratio)
                focus_x = max(last_x, min(51.5, hint.ball_target_x - 2.0))
                focus_y = 0.75 * hint.ball_target_y + 0.25 * last_y
                x = (1.0 - focus_weight) * x + focus_weight * focus_x
                y = (1.0 - focus_weight) * y + focus_weight * focus_y

            x = float(np.clip(x, -PLAYER_X_LIMIT, PLAYER_X_LIMIT))
            y = float(np.clip(y, -PLAYER_Y_LIMIT, PLAYER_Y_LIMIT))

        positions.append((x, y))

    return positions

