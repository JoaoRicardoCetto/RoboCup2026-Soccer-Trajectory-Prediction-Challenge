from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from stp_baseline.evaluation import read_tracking_frames
from stp_baseline.neural_residual import write_prediction_frames
from stp_baseline.schema import evaluated_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blend multiple submission directories with fixed weights."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Submission directories to blend.",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        required=True,
        help="Blend weights, one per input directory.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    return parser.parse_args()


def normalized_weights(weights: list[float]) -> np.ndarray:
    array = np.array(weights, dtype=np.float64)
    total = float(array.sum())
    if total <= 0:
        raise ValueError("Blend weights must have a positive sum.")
    return array / total


def main() -> None:
    args = parse_args()
    if len(args.inputs) != len(args.weights):
        raise ValueError("--inputs and --weights must have the same length.")

    weights = normalized_weights(args.weights)
    submissions = [read_tracking_frames(input_dir) for input_dir in args.inputs]
    names = sorted(submissions[0])
    columns = evaluated_columns()

    for frames_by_name in submissions[1:]:
        if sorted(frames_by_name) != names:
            raise ValueError("All submission directories must contain the same file names.")

    blended = {}
    for name in names:
        output_df = submissions[0][name].copy()
        for column in columns:
            stacked = np.vstack(
                [
                    frames_by_name[name][column].to_numpy(dtype=np.float64)
                    for frames_by_name in submissions
                ]
            )
            output_df[column] = np.round(weights @ stacked, 4)
        blended[name] = output_df

    write_prediction_frames(blended, args.output)


if __name__ == "__main__":
    main()
