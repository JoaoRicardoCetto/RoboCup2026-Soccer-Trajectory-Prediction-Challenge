from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import BALL_GOAL_X, LEFT_PLAYERS
from .config import PredictionConfig


@dataclass(frozen=True)
class PredictionHint:
    focus_player: str | None
    ball_target_x: float
    ball_target_y: float


def nearest_left_player(df: pd.DataFrame) -> str:
    last_row = df.iloc[-1]
    ball = np.array([float(last_row["b_x"]), float(last_row["b_y"])])
    best_player = "l1"
    best_distance = float("inf")

    for player in LEFT_PLAYERS:
        point = np.array([float(last_row[f"{player}_x"]), float(last_row[f"{player}_y"])])
        distance = float(np.linalg.norm(point - ball))
        if distance < best_distance:
            best_player = player
            best_distance = distance

    return best_player


def infer_focus_player(event_path: Path, df: pd.DataFrame) -> str:
    if event_path.exists():
        try:
            event_df = pd.read_csv(event_path)
        except pd.errors.EmptyDataError:
            event_df = pd.DataFrame()

        for _, row in event_df.iloc[::-1].iterrows():
            side2 = str(row.get("Side2", "")).lower()
            side1 = str(row.get("Side1", "")).lower()

            if side2 == "left":
                unum = int(row.get("Unum2", -1))
                if 1 <= unum <= 11:
                    return f"l{unum}"

            if side1 == "left":
                unum = int(row.get("Unum1", -1))
                if 1 <= unum <= 11:
                    return f"l{unum}"

    return nearest_left_player(df)


def build_prediction_hint(
    tracking_path: Path,
    df: pd.DataFrame,
    config: PredictionConfig,
) -> PredictionHint:
    event_path = tracking_path.with_name(
        tracking_path.name.replace(".tracking.csv", ".event.csv")
    )
    last_ball_y = float(df["b_y"].iloc[-1])
    ball_target_y = float(
        np.clip(
            last_ball_y * config.ball_target_y_scale,
            -config.ball_target_y_limit,
            config.ball_target_y_limit,
        )
    )
    focus_player = infer_focus_player(event_path, df)

    return PredictionHint(
        focus_player=focus_player,
        ball_target_x=BALL_GOAL_X,
        ball_target_y=ball_target_y,
    )

