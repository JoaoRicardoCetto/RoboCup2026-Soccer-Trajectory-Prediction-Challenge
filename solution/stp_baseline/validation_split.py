from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from .constants import PREDICT_FRAMES
from .mirror import mirror_tracking_frame


@dataclass(frozen=True)
class ExtractedScene:
    filename: str
    goal_index: int
    goal_cycle: int
    input_last_index: int
    input_last_cycle: int


def goal_scene_positions(df: pd.DataFrame, playmode: str = "goal_l") -> list[int]:
    goal_rows = df.index[df["playmode"] == playmode].tolist()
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


def scene_filename_from_name(source_name: str, scene_number: int, suffix: str = "") -> str:
    base = PurePosixPath(source_name).name.removesuffix(".tracking.csv")
    return f"{base}_scene{scene_number:02d}{suffix}.tracking.csv"


def split_event_data(event_df: pd.DataFrame, input_last_cycle: int) -> pd.DataFrame:
    if "Time2" in event_df.columns:
        return event_df[event_df["Time2"] <= input_last_cycle].copy()
    if "Time1" in event_df.columns:
        return event_df[event_df["Time1"] <= input_last_cycle].copy()
    return event_df.copy()


def extract_scenes_from_frames(
    source_name: str,
    df: pd.DataFrame,
    event_df: pd.DataFrame,
    input_dir: Path,
    gt_dir: Path,
    history_frames: int,
    predict_frames: int,
    keep_full_history: bool = True,
    goal_playmode: str = "goal_l",
    mirror: bool = False,
    filename_suffix: str = "",
) -> list[ExtractedScene]:
    scenes: list[ExtractedScene] = []

    for scene_number, goal_position in enumerate(
        goal_scene_positions(df, playmode=goal_playmode), start=1
    ):
        if not is_eligible_goal_scene(df, goal_position, history_frames, predict_frames):
            continue

        input_last_position = goal_position - predict_frames
        target_start_position = input_last_position + 1
        target_end_position = goal_position + 1

        if keep_full_history:
            input_start_position = 0
        else:
            input_start_position = max(0, input_last_position - history_frames + 1)

        input_df = df.iloc[input_start_position : input_last_position + 1].copy()
        target_df = df.iloc[target_start_position:target_end_position].copy()
        if len(target_df) != predict_frames:
            continue

        if mirror:
            input_df = mirror_tracking_frame(input_df)
            target_df = mirror_tracking_frame(target_df)

        filename = scene_filename_from_name(source_name, scene_number, suffix=filename_suffix)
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


def extract_scenes_from_file(
    tracking_path: Path,
    input_dir: Path,
    gt_dir: Path,
    history_frames: int,
    predict_frames: int,
    keep_full_history: bool = True,
    goal_playmode: str = "goal_l",
    mirror: bool = False,
    filename_suffix: str = "",
) -> list[ExtractedScene]:
    df = pd.read_csv(tracking_path)
    event_path = tracking_path.with_name(
        tracking_path.name.replace(".tracking.csv", ".event.csv")
    )
    event_df = pd.read_csv(event_path) if event_path.exists() else pd.DataFrame()
    return extract_scenes_from_frames(
        source_name=tracking_path.name,
        df=df,
        event_df=event_df,
        input_dir=input_dir,
        gt_dir=gt_dir,
        history_frames=history_frames,
        predict_frames=predict_frames,
        keep_full_history=keep_full_history,
        goal_playmode=goal_playmode,
        mirror=mirror,
        filename_suffix=filename_suffix,
    )


def extract_validation_split(
    source_dir: Path,
    output_dir: Path,
    history_frames: int = 50,
    predict_frames: int = PREDICT_FRAMES,
    recursive: bool = False,
    max_files: int | None = None,
    keep_full_history: bool = True,
    goal_playmode: str = "goal_l",
    mirror: bool = False,
    filename_suffix: str = "",
) -> list[ExtractedScene]:
    input_dir = output_dir / "input"
    gt_dir = output_dir / "ground-truth"
    input_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    scenes: list[ExtractedScene] = []
    tracking_paths = sorted(
        source_dir.rglob("*.tracking.csv")
        if recursive
        else source_dir.glob("*.tracking.csv")
    )
    if max_files is not None:
        tracking_paths = tracking_paths[:max_files]

    for tracking_path in tracking_paths:
        scenes.extend(
            extract_scenes_from_file(
                tracking_path=tracking_path,
                input_dir=input_dir,
                gt_dir=gt_dir,
                history_frames=history_frames,
                predict_frames=predict_frames,
                keep_full_history=keep_full_history,
                goal_playmode=goal_playmode,
                mirror=mirror,
                filename_suffix=filename_suffix,
            )
        )

    return scenes


def read_csv_member(zip_file: ZipFile, member_name: str) -> pd.DataFrame:
    with zip_file.open(member_name) as file_obj:
        try:
            return pd.read_csv(file_obj)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()


def extract_validation_split_from_zip(
    archive_path: Path,
    output_dir: Path,
    history_frames: int = 50,
    predict_frames: int = PREDICT_FRAMES,
    max_files: int | None = None,
    keep_full_history: bool = True,
    goal_playmode: str = "goal_l",
    mirror: bool = False,
    filename_suffix: str = "",
) -> list[ExtractedScene]:
    input_dir = output_dir / "input"
    gt_dir = output_dir / "ground-truth"
    input_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    scenes: list[ExtractedScene] = []
    processed_files = 0
    with ZipFile(archive_path) as zip_file:
        members = sorted(
            member
            for member in zip_file.namelist()
            if member.lower().endswith(".tracking.csv")
        )
        event_member_names = {
            member
            for member in zip_file.namelist()
            if member.lower().endswith(".event.csv")
        }
        event_members_by_name = {
            PurePosixPath(member).name: member
            for member in event_member_names
        }

        for tracking_member in members:
            if max_files is not None and processed_files >= max_files:
                break

            tracking_df = read_csv_member(zip_file, tracking_member)
            event_name = PurePosixPath(tracking_member).name.replace(
                ".tracking.csv", ".event.csv"
            )
            sibling_event_member = str(
                PurePosixPath(tracking_member).with_name(event_name)
            )
            event_member = (
                sibling_event_member
                if sibling_event_member in event_member_names
                else event_members_by_name.get(event_name)
            )
            event_df = (
                read_csv_member(zip_file, event_member)
                if event_member is not None
                else pd.DataFrame()
            )
            scenes.extend(
                extract_scenes_from_frames(
                    source_name=tracking_member,
                    df=tracking_df,
                    event_df=event_df,
                    input_dir=input_dir,
                    gt_dir=gt_dir,
                    history_frames=history_frames,
                    predict_frames=predict_frames,
                    keep_full_history=keep_full_history,
                    goal_playmode=goal_playmode,
                    mirror=mirror,
                    filename_suffix=filename_suffix,
                )
            )
            processed_files += 1

    return scenes


def build_split_report(source: Path, output_dir: Path, scenes: list[ExtractedScene]) -> str:
    lines = [
        "# Validation Split Report",
        "",
        f"- Source: `{source}`",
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
