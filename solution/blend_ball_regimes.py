from __future__ import annotations

import argparse
from pathlib import Path

from stp_baseline.ball_regimes import REGIME_NAMES
from stp_baseline.evaluation import read_tracking_frames
from stp_baseline.neural_residual import write_prediction_frames
from run_ball_regime_blend_sweep import blend_by_regime, validate_frame_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blend only ball columns using candidate weights selected by input ball regime."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input tracking directory.")
    parser.add_argument("--base", type=Path, required=True, help="Base submission directory.")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate submission directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument(
        "--weight",
        action="append",
        default=[],
        metavar="REGIME:WEIGHT",
        help="Regime candidate weight, for example fast_goal:0.45.",
    )
    parser.add_argument("--default-weight", type=float, default=0.35)
    return parser.parse_args()


def parse_weights(raw_items: list[str], default_weight: float) -> dict[str, float]:
    weights = {name: default_weight for name in REGIME_NAMES}
    for raw in raw_items:
        if ":" not in raw:
            raise ValueError(f"Invalid weight '{raw}'. Expected REGIME:WEIGHT.")
        name, value = raw.split(":", 1)
        name = name.strip()
        if name not in weights:
            raise ValueError(f"Unknown ball regime '{name}'. Valid regimes: {', '.join(REGIME_NAMES)}.")
        weights[name] = float(value)
    return weights


def main() -> None:
    args = parse_args()
    input_frames = read_tracking_frames(args.input)
    base_frames = read_tracking_frames(args.base)
    candidate_frames = read_tracking_frames(args.candidate)
    validate_frame_names(input_frames, base_frames, candidate_frames)
    write_prediction_frames(
        blend_by_regime(
            input_frames=input_frames,
            base_frames=base_frames,
            candidate_frames=candidate_frames,
            weights=parse_weights(args.weight, args.default_weight),
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
