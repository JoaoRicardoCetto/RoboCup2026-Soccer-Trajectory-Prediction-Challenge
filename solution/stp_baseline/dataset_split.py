from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSplitSummary:
    train_count: int
    validation_count: int
    validation_stride: int
    validation_offset: int


def tracking_names(input_dir: Path) -> list[str]:
    return sorted(path.name for path in input_dir.glob("*.tracking.csv"))


def copy_if_exists(source: Path, destination: Path) -> None:
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def copy_scene(
    scene_name: str,
    source_input_dir: Path,
    source_gt_dir: Path,
    target_input_dir: Path,
    target_gt_dir: Path,
) -> None:
    input_tracking = source_input_dir / scene_name
    gt_tracking = source_gt_dir / scene_name
    event_name = scene_name.replace(".tracking.csv", ".event.csv")

    copy_if_exists(input_tracking, target_input_dir / scene_name)
    copy_if_exists(source_input_dir / event_name, target_input_dir / event_name)
    copy_if_exists(gt_tracking, target_gt_dir / scene_name)


def split_scene_dataset(
    source_dir: Path,
    output_dir: Path,
    validation_stride: int = 5,
    validation_offset: int = 0,
) -> DatasetSplitSummary:
    if validation_stride <= 1:
        raise ValueError("validation_stride must be greater than 1.")
    if not 0 <= validation_offset < validation_stride:
        raise ValueError("validation_offset must be in [0, validation_stride).")

    source_input_dir = source_dir / "input"
    source_gt_dir = source_dir / "ground-truth"
    train_input_dir = output_dir / "train" / "input"
    train_gt_dir = output_dir / "train" / "ground-truth"
    validation_input_dir = output_dir / "validation" / "input"
    validation_gt_dir = output_dir / "validation" / "ground-truth"

    names = tracking_names(source_input_dir)
    train_count = 0
    validation_count = 0

    for index, scene_name in enumerate(names):
        is_validation = index % validation_stride == validation_offset
        if is_validation:
            copy_scene(
                scene_name,
                source_input_dir,
                source_gt_dir,
                validation_input_dir,
                validation_gt_dir,
            )
            validation_count += 1
        else:
            copy_scene(scene_name, source_input_dir, source_gt_dir, train_input_dir, train_gt_dir)
            train_count += 1

    return DatasetSplitSummary(
        train_count=train_count,
        validation_count=validation_count,
        validation_stride=validation_stride,
        validation_offset=validation_offset,
    )


def build_dataset_split_report(
    source_dir: Path,
    output_dir: Path,
    summary: DatasetSplitSummary,
) -> str:
    return "\n".join(
        [
            "# Scene Dataset Split Report",
            "",
            f"- Source directory: `{source_dir}`",
            f"- Output directory: `{output_dir}`",
            f"- Training scenes: {summary.train_count}",
            f"- Validation scenes: {summary.validation_count}",
            f"- Validation stride: {summary.validation_stride}",
            f"- Validation offset: {summary.validation_offset}",
            "",
        ]
    )
