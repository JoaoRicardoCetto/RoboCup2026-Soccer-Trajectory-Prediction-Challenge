from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .constants import PREDICT_FRAMES


@dataclass(frozen=True)
class ExtractedScene:
    filename: str
    goal_index: int
    goal_cycle: int
    input_last_index: int
    input_last_cycle: int


def goal_scene_positions(df: pd.DataFrame) -> list[int]:
    goal_rows = df.index[df["playmode"] == "goal_l"].tolist()
    if not goal_rows:
        return []

    positions: list[int] = []
    previous = None
    for position in goal_rows:
        if previous is None or position != previous + 1:
            positions.append(position)
        previous = position
    return positions


def is_eligible_goal_scene(
    df: pd.DataFrame,
    goal_position: int,
    history_frames: int,
    predict_frames: int,
) -> bool:
    if goal_position < history_frames or goal_position < predict_frames:
        return False

    history = df.iloc[goal_position - history_frames : goal_position]
    if len(history) != history_frames:
        return False

    return bool((history["playmode"] == "play_on").all())


def scene_filename(source_path: Path, scene_number: int) -> str:
    base = source_path.name.removesuffix(".tracking.csv")
    return f"{base}_scene{scene_number:02d}.tracking.csv"


def split_event_data(event_df: pd.DataFrame, input_last_cycle: int) -> pd.DataFrame:
    if "Time2" in event_df.columns:
        return event_df[event_df["Time2"] <= input_last_cycle].copy()
    if "Time1" in event_df.columns:
        return event_df[event_df["Time1"] <= input_last_cycle].copy()
    return event_df.copy()


def extract_scenes_from_file(
    tracking_path: Path,
    input_dir: Path,
    gt_dir: Path,
    history_frames: int,
    predict_frames: int,
) -> list[ExtractedScene]:
    df = pd.read_csv(tracking_path)
    event_path = tracking_path.with_name(
        tracking_path.name.replace(".tracking.csv", ".event.csv")
    )
    event_df = pd.read_csv(event_path) if event_path.exists() else pd.DataFrame()
    scenes: list[ExtractedScene] = []

    for scene_number, goal_position in enumerate(goal_scene_positions(df), start=1):
        if not is_eligible_goal_scene(df, goal_position, history_frames, predict_frames):
            continue

        input_last_position = goal_position - predict_frames
        target_start_position = input_last_position + 1
        target_end_position = goal_position + 1

        input_df = df.iloc[: input_last_position + 1].copy()
        target_df = df.iloc[target_start_position:target_end_position].copy()
        if len(target_df) != predict_frames:
            continue

        filename = scene_filename(tracking_path, scene_number)
        input_df.to_csv(input_dir / filename, index=False)
        target_df.to_csv(gt_dir / filename, index=False)

        if not event_df.empty:
            input_last_cycle = int(input_df["cycle"].iloc[-1])
            split_event_df = split_event_data(event_df, input_last_cycle)
            event_filename = filename.replace(".tracking.csv", ".event.csv")
            split_event_df.to_csv(input_dir / event_filename, index=False)
        else:
            input_last_cycle = int(input_df["cycle"].iloc[-1])

        scenes.append(
            ExtractedScene(
                filename=filename,
                goal_index=int(df["#"].iloc[goal_position]),
                goal_cycle=int(df["cycle"].iloc[goal_position]),
                input_last_index=int(input_df["#"].iloc[-1]),
                input_last_cycle=input_last_cycle,
            )
        )

    return scenes


def extract_validation_split(
    source_dir: Path,
    output_dir: Path,
    history_frames: int = 50,
    predict_frames: int = PREDICT_FRAMES,
) -> list[ExtractedScene]:
    input_dir = output_dir / "input"
    gt_dir = output_dir / "ground-truth"
    input_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    scenes: list[ExtractedScene] = []
    for tracking_path in sorted(source_dir.glob("*.tracking.csv")):
        scenes.extend(
            extract_scenes_from_file(
                tracking_path=tracking_path,
                input_dir=input_dir,
                gt_dir=gt_dir,
                history_frames=history_frames,
                predict_frames=predict_frames,
            )
        )

    return scenes


def build_split_report(source_dir: Path, output_dir: Path, scenes: list[ExtractedScene]) -> str:
    lines = [
        "# Validation Split Report",
        "",
        f"- Source directory: `{source_dir}`",
        f"- Output directory: `{output_dir}`",
        f"- Extracted scenes: {len(scenes)}",
        "",
    ]

    if scenes:
        lines.extend(
            [
                "| File | Goal # | Goal Cycle | Input Last # | Input Last Cycle |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for scene in scenes:
            lines.append(
                f"| `{scene.filename}` | {scene.goal_index} | {scene.goal_cycle} | "
                f"{scene.input_last_index} | {scene.input_last_cycle} |"
            )
        lines.append("")

    return "\n".join(lines)

