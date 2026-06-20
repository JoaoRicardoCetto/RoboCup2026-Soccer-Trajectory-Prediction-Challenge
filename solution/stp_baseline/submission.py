from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import BASELINE_CONFIG, PredictionConfig
from .hints import PredictionHint, build_prediction_hint
from .motion import predict_positions
from .schema import tracking_prefixes


def set_future_indices(future_df: pd.DataFrame, df: pd.DataFrame, frames: int) -> None:
    last_index = int(df["#"].iloc[-1])
    for row_idx in range(frames):
        future_df.at[row_idx, "#"] = last_index + row_idx + 1

    if "cycle" in future_df.columns:
        last_cycle = int(df["cycle"].iloc[-1])
        for row_idx in range(frames):
            future_df.at[row_idx, "cycle"] = last_cycle + row_idx + 1


def set_future_metadata(future_df: pd.DataFrame, df: pd.DataFrame, frames: int) -> None:
    if "stopped" in future_df.columns:
        future_df["stopped"] = 0

    if "playmode" in future_df.columns:
        future_df["playmode"] = "play_on"
        future_df.at[frames - 1, "playmode"] = "goal_l"

    if "l_score" in future_df.columns:
        last_left_score = int(df["l_score"].iloc[-1])
        future_df["l_score"] = last_left_score
        future_df.at[frames - 1, "l_score"] = last_left_score + 1


def set_positions_and_velocities(
    future_df: pd.DataFrame,
    df: pd.DataFrame,
    prefixes: list[str],
    frames: int,
    hint: PredictionHint,
    config: PredictionConfig,
) -> None:
    predicted: dict[str, list[tuple[float, float]]] = {}
    for prefix in prefixes:
        predicted[prefix] = predict_positions(df, prefix, frames, hint, config)

    for row_idx in range(frames):
        for prefix, positions in predicted.items():
            x, y = positions[row_idx]
            future_df.at[row_idx, f"{prefix}_x"] = round(x, 4)
            future_df.at[row_idx, f"{prefix}_y"] = round(y, 4)

    for prefix, positions in predicted.items():
        vx_col = f"{prefix}_vx"
        vy_col = f"{prefix}_vy"
        if vx_col not in future_df.columns or vy_col not in future_df.columns:
            continue

        previous_x = float(df[f"{prefix}_x"].iloc[-1])
        previous_y = float(df[f"{prefix}_y"].iloc[-1])
        for row_idx, (x, y) in enumerate(positions):
            future_df.at[row_idx, vx_col] = round(x - previous_x, 4)
            future_df.at[row_idx, vy_col] = round(y - previous_y, 4)
            previous_x = x
            previous_y = y


def generate_submission_frame(
    input_path: Path,
    df: pd.DataFrame,
    frames: int,
    config: PredictionConfig = BASELINE_CONFIG,
) -> pd.DataFrame:
    if df.empty:
        raise ValueError(f"Input file is empty: {input_path}")

    future_df = pd.DataFrame(
        [df.iloc[-1].to_dict() for _ in range(frames)],
        columns=df.columns,
    )
    prefixes = tracking_prefixes(df.columns)
    hint = build_prediction_hint(input_path, df, config)

    set_future_indices(future_df, df, frames)
    set_future_metadata(future_df, df, frames)
    set_positions_and_velocities(future_df, df, prefixes, frames, hint, config)

    return future_df


def generate_submission_file(
    input_path: Path,
    output_path: Path,
    frames: int,
    config: PredictionConfig = BASELINE_CONFIG,
) -> None:
    df = pd.read_csv(input_path)
    future_df = generate_submission_frame(input_path, df, frames, config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    future_df.to_csv(output_path, index=False)


def generate_submission(
    input_dir: Path,
    output_dir: Path,
    frames: int,
    config: PredictionConfig = BASELINE_CONFIG,
    verbose: bool = True,
) -> None:
    tracking_files = sorted(input_dir.glob("*.tracking.csv"))
    if not tracking_files:
        raise FileNotFoundError(f"No .tracking.csv files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for input_path in tracking_files:
        output_path = output_dir / input_path.name
        generate_submission_file(input_path, output_path, frames, config)
        if verbose:
            print(f"Wrote {output_path}")

