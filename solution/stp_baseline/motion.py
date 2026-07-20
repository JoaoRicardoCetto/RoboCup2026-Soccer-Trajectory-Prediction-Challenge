from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PredictionConfig
from .constants import BALL_X_LIMIT, BALL_Y_LIMIT, LEFT_PLAYERS, PLAYER_X_LIMIT, PLAYER_Y_LIMIT
from .hints import PredictionHint
from .math_utils import decayed_factor, limit_vector, smoothstep, weighted_average


def estimate_velocity(
    df: pd.DataFrame,
    prefix: str,
    config: PredictionConfig,
) -> tuple[float, float]:
    x_col = f"{prefix}_x"
    y_col = f"{prefix}_y"
    vx_col = f"{prefix}_vx"
    vy_col = f"{prefix}_vy"

    recent_positions = (
        df[[x_col, y_col]].tail(config.velocity_window + 1).astype(float).to_numpy()
    )
    if len(recent_positions) >= 2:
        position_velocity = (
            recent_positions[-1] - recent_positions[0]
        ) / max(len(recent_positions) - 1, 1)
    else:
        position_velocity = np.array([0.0, 0.0])

    if vx_col in df.columns and vy_col in df.columns:
        recent_velocity = (
            df[[vx_col, vy_col]].tail(config.velocity_window).astype(float).to_numpy()
        )
        explicit_velocity = weighted_average(recent_velocity)
        if prefix == "b":
            explicit_weight = config.ball_velocity_weight
        else:
            explicit_weight = config.player_velocity_weight
        velocity = (
            explicit_weight * explicit_velocity
            + (1.0 - explicit_weight) * position_velocity
        )
    else:
        velocity = position_velocity

    max_speed = config.ball_max_speed if prefix == "b" else config.player_max_speed
    vx, vy = limit_vector(float(velocity[0]), float(velocity[1]), max_speed)
    return vx, vy


def predict_positions(
    df: pd.DataFrame,
    prefix: str,
    frames: int,
    hint: PredictionHint,
    config: PredictionConfig,
) -> list[tuple[float, float]]:
    last_x = float(df[f"{prefix}_x"].iloc[-1])
    last_y = float(df[f"{prefix}_y"].iloc[-1])
    vx, vy = estimate_velocity(df, prefix, config)
    positions: list[tuple[float, float]] = []

    for step in range(1, frames + 1):
        ratio = step / frames
        if prefix == "b":
            factor = decayed_factor(step, config.ball_decay)
            x = last_x + vx * factor
            y = last_y + vy * factor
            target_weight = float(
                np.clip(config.ball_target_weight * smoothstep(ratio), 0.0, 1.0)
            )
            x = (1.0 - target_weight) * x + target_weight * hint.ball_target_x
            y = (1.0 - target_weight) * y + target_weight * hint.ball_target_y
            x = float(np.clip(x, -BALL_X_LIMIT, BALL_X_LIMIT))
            y = float(np.clip(y, -BALL_Y_LIMIT, BALL_Y_LIMIT))
        else:
            factor = decayed_factor(step, config.player_decay)
            x = last_x + vx * factor
            y = last_y + vy * factor

            if prefix == hint.focus_player:
                focus_weight = config.focus_weight * smoothstep(ratio)
                focus_x = max(
                    last_x,
                    min(config.focus_x_limit, hint.ball_target_x - config.focus_goal_margin),
                )
                focus_y = (
                    config.focus_y_target_weight * hint.ball_target_y
                    + (1.0 - config.focus_y_target_weight) * last_y
                )
                x = (1.0 - focus_weight) * x + focus_weight * focus_x
                y = (1.0 - focus_weight) * y + focus_weight * focus_y
            elif (
                prefix in LEFT_PLAYERS
                and last_x >= config.support_min_x
                and config.support_weight > 0.0
            ):
                support_weight = config.support_weight * smoothstep(ratio)
                support_x = max(
                    last_x,
                    min(config.focus_x_limit, hint.ball_target_x - config.support_goal_margin),
                )
                support_y = (
                    config.support_y_target_weight * hint.ball_target_y
                    + (1.0 - config.support_y_target_weight) * last_y
                )
                x = (1.0 - support_weight) * x + support_weight * support_x
                y = (1.0 - support_weight) * y + support_weight * support_y

            x = float(np.clip(x, -PLAYER_X_LIMIT, PLAYER_X_LIMIT))
            y = float(np.clip(y, -PLAYER_Y_LIMIT, PLAYER_Y_LIMIT))

        positions.append((x, y))

    return positions

