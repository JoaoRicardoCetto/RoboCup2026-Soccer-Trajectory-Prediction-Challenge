from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge a real train split with a mirrored goal_r scene library into an "
            "augmented train split, leaving validation untouched."
        )
    )
    parser.add_argument("--base-split", type=Path, required=True, help="Existing split root with train/ and validation/.")
    parser.add_argument("--mirrored-scenes", type=Path, required=True, help="Directory with input/ and ground-truth/ mirrored scenes.")
    parser.add_argument("--output", type=Path, required=True, help="Output split root to create.")
    return parser.parse_args()


def copy_tree_contents(source: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in source.iterdir():
        shutil.copy2(item, destination / item.name)
        count += 1
    return count


def main() -> None:
    args = parse_args()

    train_input = args.output / "train" / "input"
    train_gt = args.output / "train" / "ground-truth"
    validation_input = args.output / "validation" / "input"
    validation_gt = args.output / "validation" / "ground-truth"

    copy_tree_contents(args.base_split / "train" / "input", train_input)
    copy_tree_contents(args.base_split / "train" / "ground-truth", train_gt)
    copy_tree_contents(args.base_split / "validation" / "input", validation_input)
    copy_tree_contents(args.base_split / "validation" / "ground-truth", validation_gt)

    mirrored_input_count = copy_tree_contents(args.mirrored_scenes / "input", train_input)
    mirrored_gt_count = copy_tree_contents(args.mirrored_scenes / "ground-truth", train_gt)

    train_scene_count = len(list(train_gt.glob("*.tracking.csv")))
    validation_scene_count = len(list(validation_gt.glob("*.tracking.csv")))

    print(f"Mirrored input files added: {mirrored_input_count}")
    print(f"Mirrored ground-truth files added: {mirrored_gt_count}")
    print(f"Augmented train scenes: {train_scene_count}")
    print(f"Validation scenes (untouched): {validation_scene_count}")


if __name__ == "__main__":
    main()
