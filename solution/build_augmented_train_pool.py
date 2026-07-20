from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from stp_baseline.dataset_split import match_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an augmented training pool from a clean match-level split's "
            "train scenes plus mirrored own-matchup scenes and capped opponent "
            "scenes, without ever leaking a validation match into training."
        )
    )
    parser.add_argument("--clean-split", type=Path, required=True, help="Match-level split root with train/ and validation/.")
    parser.add_argument("--mirrored-scenes", type=Path, help="Directory with input/ and ground-truth/ mirrored own-matchup scenes.")
    parser.add_argument(
        "--opponent-scenes",
        type=Path,
        nargs="*",
        default=[],
        help="One or more opponent-archive scene directories (each with input/ and ground-truth/).",
    )
    parser.add_argument("--opponent-cap", type=int, default=1000, help="Max scenes to take per opponent archive.")
    parser.add_argument("--output", type=Path, required=True, help="Output split root to create.")
    return parser.parse_args()


def copy_scene_files(gt_file: Path, source_input_dir: Path, target_input_dir: Path, target_gt_dir: Path) -> None:
    name = gt_file.name
    target_gt_dir.mkdir(parents=True, exist_ok=True)
    target_input_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gt_file, target_gt_dir / name)
    input_file = source_input_dir / name
    if input_file.exists():
        shutil.copy2(input_file, target_input_dir / name)
    event_file = source_input_dir / name.replace(".tracking.csv", ".event.csv")
    if event_file.exists():
        shutil.copy2(event_file, target_input_dir / name.replace(".tracking.csv", ".event.csv"))


def main() -> None:
    args = parse_args()

    train_input = args.output / "train" / "input"
    train_gt = args.output / "train" / "ground-truth"
    validation_input = args.output / "validation" / "input"
    validation_gt = args.output / "validation" / "ground-truth"

    validation_matches = {
        match_id(p.name)
        for p in (args.clean_split / "validation" / "ground-truth").glob("*.tracking.csv")
    }

    validation_input.mkdir(parents=True, exist_ok=True)
    validation_gt.mkdir(parents=True, exist_ok=True)
    for gt_file in (args.clean_split / "validation" / "ground-truth").glob("*.tracking.csv"):
        copy_scene_files(gt_file, args.clean_split / "validation" / "input", validation_input, validation_gt)

    counts = {"real_train": 0, "mirrored_train": 0, "mirrored_skipped_leak": 0}

    for gt_file in (args.clean_split / "train" / "ground-truth").glob("*.tracking.csv"):
        copy_scene_files(gt_file, args.clean_split / "train" / "input", train_input, train_gt)
        counts["real_train"] += 1

    if args.mirrored_scenes is not None:
        for gt_file in (args.mirrored_scenes / "ground-truth").glob("*.tracking.csv"):
            if match_id(gt_file.name) in validation_matches:
                counts["mirrored_skipped_leak"] += 1
                continue
            copy_scene_files(gt_file, args.mirrored_scenes / "input", train_input, train_gt)
            counts["mirrored_train"] += 1

    for opponent_dir in args.opponent_scenes:
        gt_files = sorted((opponent_dir / "ground-truth").glob("*.tracking.csv"))[: args.opponent_cap]
        for gt_file in gt_files:
            copy_scene_files(gt_file, opponent_dir / "input", train_input, train_gt)
        counts[opponent_dir.name] = len(gt_files)

    total_train = len(list(train_gt.glob("*.tracking.csv")))
    total_validation = len(list(validation_gt.glob("*.tracking.csv")))

    print("Counts:", counts)
    print(f"Total train scenes: {total_train}")
    print(f"Total validation scenes (real-only, untouched): {total_validation}")


if __name__ == "__main__":
    main()
