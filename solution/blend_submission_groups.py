from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from stp_baseline.evaluation import read_tracking_frames
from stp_baseline.neural_residual import write_prediction_frames
from stp_baseline.schema import evaluated_columns


@dataclass(frozen=True)
class ObjectGroup:
    name: str
    objects: tuple[str, ...]
    weight: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blend a base submission with a candidate submission using object groups."
    )
    parser.add_argument("--base", type=Path, required=True, help="Base submission directory.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate submission directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="NAME:OBJECTS:WEIGHT",
        help="Object group blend rule, for example ball:b:0.15.",
    )
    parser.add_argument(
        "--default-weight",
        type=float,
        default=0.0,
        help="Candidate weight for objects not covered by a custom group.",
    )
    return parser.parse_args()


def evaluated_objects() -> list[str]:
    return [column[:-2] for column in evaluated_columns()[0::2]]


def parse_group(raw: str) -> ObjectGroup:
    parts = raw.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid group '{raw}'. Expected format NAME:OBJECTS:WEIGHT.")

    name, raw_objects, raw_weight = parts
    name = name.strip()
    if not name:
        raise ValueError(f"Invalid group '{raw}': group name is empty.")

    objects = tuple(
        object_name.strip()
        for object_name in raw_objects.split(",")
        if object_name.strip()
    )
    if not objects:
        raise ValueError(f"Invalid group '{raw}': at least one object is required.")

    valid_objects = set(evaluated_objects())
    unknown = sorted(set(objects) - valid_objects)
    if unknown:
        raise ValueError(f"Invalid group '{raw}': unknown objects {', '.join(unknown)}.")

    return ObjectGroup(name=name, objects=objects, weight=float(raw_weight))


def object_weights(groups: list[ObjectGroup], default_weight: float) -> dict[str, float]:
    weights = {object_name: default_weight for object_name in evaluated_objects()}
    for group in groups:
        for object_name in group.objects:
            weights[object_name] = group.weight
    return weights


def validate_names(
    base_frames: dict[str, pd.DataFrame],
    candidate_frames: dict[str, pd.DataFrame],
) -> list[str]:
    base_names = sorted(base_frames)
    candidate_names = sorted(candidate_frames)
    if base_names != candidate_names:
        raise ValueError("Base and candidate submissions must have matching file names.")
    return base_names


def blend_frames(
    base_dir: Path,
    candidate_dir: Path,
    weights: dict[str, float],
) -> dict[str, pd.DataFrame]:
    base_frames = read_tracking_frames(base_dir)
    candidate_frames = read_tracking_frames(candidate_dir)
    names = validate_names(base_frames, candidate_frames)
    output_frames = {}

    for name in names:
        output_df = base_frames[name].copy()
        for column in evaluated_columns():
            weight = weights[column[:-2]]
            output_df[column] = np.round(
                (1.0 - weight) * base_frames[name][column].to_numpy(dtype=float)
                + weight * candidate_frames[name][column].to_numpy(dtype=float),
                4,
            )
        output_frames[name] = output_df

    return output_frames


def main() -> None:
    args = parse_args()
    groups = [parse_group(raw_group) for raw_group in args.group]
    weights = object_weights(groups, args.default_weight)
    write_prediction_frames(blend_frames(args.base, args.candidate, weights), args.output)


if __name__ == "__main__":
    main()
