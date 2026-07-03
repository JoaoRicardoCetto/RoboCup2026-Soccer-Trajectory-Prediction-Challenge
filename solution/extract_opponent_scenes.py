from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from stp_baseline.validation_split import (
    ExtractedScene,
    build_split_report,
    extract_scenes_from_frames,
    read_csv_member,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract both real goal_l and mirrored goal_r scenes directly from a "
            "downloaded RoboCup2D CSV archive, without extracting the full archive "
            "to disk. Useful for adding real HELIOS2024/CYRUS matches against other "
            "opponents without needing to keep the full multi-GB dataset on disk."
        )
    )
    parser.add_argument("--archive", type=Path, required=True, help="Path to a *_csv.zip archive.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (input/ and ground-truth/).")
    parser.add_argument("--report", type=Path, help="Optional markdown report path.")
    parser.add_argument("--max-files", type=int, help="Optional maximum number of tracking files to read.")
    return parser.parse_args()


def extract_both_from_zip(
    archive_path: Path,
    output_dir: Path,
    max_files: int | None = None,
) -> list[ExtractedScene]:
    input_dir = output_dir / "input"
    gt_dir = output_dir / "ground-truth"
    input_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    scenes: list[ExtractedScene] = []
    processed_files = 0

    with ZipFile(archive_path) as zip_file:
        members = sorted(
            member for member in zip_file.namelist() if member.lower().endswith(".tracking.csv")
        )
        event_member_names = {
            member for member in zip_file.namelist() if member.lower().endswith(".event.csv")
        }
        event_members_by_name = {
            PurePosixPath(member).name: member for member in event_member_names
        }

        for tracking_member in members:
            if max_files is not None and processed_files >= max_files:
                break

            tracking_df = read_csv_member(zip_file, tracking_member)
            event_name = PurePosixPath(tracking_member).name.replace(".tracking.csv", ".event.csv")
            sibling_event_member = str(PurePosixPath(tracking_member).with_name(event_name))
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

            for goal_playmode, mirror, suffix in (
                ("goal_l", False, ""),
                ("goal_r", True, "_mirrored"),
            ):
                scenes.extend(
                    extract_scenes_from_frames(
                        source_name=tracking_member,
                        df=tracking_df,
                        event_df=event_df,
                        input_dir=input_dir,
                        gt_dir=gt_dir,
                        history_frames=50,
                        predict_frames=30,
                        keep_full_history=True,
                        goal_playmode=goal_playmode,
                        mirror=mirror,
                        filename_suffix=suffix,
                    )
                )
            processed_files += 1

    return scenes


def main() -> None:
    args = parse_args()
    scenes = extract_both_from_zip(args.archive, args.output, max_files=args.max_files)
    report = build_split_report(args.archive, args.output, scenes)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
