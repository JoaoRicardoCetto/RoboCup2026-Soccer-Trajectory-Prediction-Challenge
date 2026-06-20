from __future__ import annotations

import argparse
from pathlib import Path

from .config import get_profile, profile_names
from .constants import PREDICT_FRAMES
from .submission import generate_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a baseline submission for the STP challenge."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing input .tracking.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where predicted .tracking.csv files will be written.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=PREDICT_FRAMES,
        help="Number of future frames to predict.",
    )
    parser.add_argument(
        "--profile",
        choices=profile_names(),
        default="local_validation_tuned",
        help="Prediction parameter profile.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_submission(args.input, args.output, args.frames, get_profile(args.profile))

