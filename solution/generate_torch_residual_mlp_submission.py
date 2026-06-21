from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from stp_baseline.config import get_profile, profile_names
from stp_baseline.neural_residual import (
    build_residual_dataset,
    generate_base_predictions,
    generate_heuristic_predictions,
    residuals_to_frames,
    write_prediction_frames,
)
from stp_baseline.templates import template_feature_modes
from stp_baseline.torch_residual_mlp import (
    PyTorchRequiredError,
    import_torch,
    load_torch_residual_mlp_checkpoint,
    predict_torch_residual_mlp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a submission with a trained PyTorch deep residual MLP."
    )
    parser.add_argument("--input", type=Path, required=True, help="Target input directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output submission directory.")
    parser.add_argument("--model", type=Path, required=True, help="Trained .pt checkpoint path.")
    parser.add_argument("--base-dir", type=Path, help="Optional precomputed base prediction directory.")
    parser.add_argument("--heuristic-dir", type=Path, help="Optional precomputed heuristic prediction directory.")
    parser.add_argument("--template-input", type=Path, help="Template input directory.")
    parser.add_argument("--template-gt", type=Path, help="Template ground-truth directory.")
    parser.add_argument(
        "--profile",
        choices=profile_names(),
        default="local_validation_tuned",
        help="Base heuristic profile used before template blending.",
    )
    parser.add_argument("--template-weight", type=float, default=0.78)
    parser.add_argument("--template-count", type=int, default=10)
    parser.add_argument("--ball-template-weight", type=float, default=0.75)
    parser.add_argument("--player-template-weight", type=float, default=0.78)
    parser.add_argument(
        "--template-feature-mode",
        choices=template_feature_modes(),
        default="ball_motion",
        help="Feature set used to retrieve nearest templates.",
    )
    parser.add_argument("--alpha", type=float, help="Override residual blend strength.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, cuda, or cuda:0.")
    parser.add_argument(
        "--allow-self-template",
        action="store_true",
        help="Allow a target file to use a same-named template. Use only for debugging.",
    )
    return parser.parse_args()


def ensure_base_dir(args: argparse.Namespace, temp_path: Path) -> Path:
    if args.base_dir is not None:
        return args.base_dir
    if args.template_input is None or args.template_gt is None:
        raise ValueError("--template-input and --template-gt are required when --base-dir is omitted.")

    base_dir = temp_path / "base"
    generate_base_predictions(
        input_dir=args.input,
        template_input_dir=args.template_input,
        template_gt_dir=args.template_gt,
        output_dir=base_dir,
        config=get_profile(args.profile),
        template_weight=args.template_weight,
        template_count=args.template_count,
        ball_template_weight=args.ball_template_weight,
        player_template_weight=args.player_template_weight,
        template_feature_mode=args.template_feature_mode,
        leave_one_out=not args.allow_self_template,
    )
    return base_dir


def ensure_heuristic_dir(args: argparse.Namespace, temp_path: Path, required: bool) -> Path | None:
    if not required:
        return None
    if args.heuristic_dir is not None:
        return args.heuristic_dir

    heuristic_dir = temp_path / "heuristic"
    generate_heuristic_predictions(args.input, heuristic_dir, get_profile(args.profile))
    return heuristic_dir


def main() -> None:
    args = parse_args()
    import_torch()

    model, checkpoint, device_name = load_torch_residual_mlp_checkpoint(args.model, args.device)
    metadata = checkpoint["metadata"]
    history_frames = int(checkpoint["history_frames"])
    alpha = float(checkpoint["alpha"] if args.alpha is None else args.alpha)
    target_columns = [str(column) for column in checkpoint["target_columns"]]
    residual_feature_mode = metadata.get("residual_feature_mode", "standard")

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        base_dir = ensure_base_dir(args, temp_path)
        heuristic_dir = ensure_heuristic_dir(
            args,
            temp_path,
            required=residual_feature_mode != "standard",
        )
        dataset = build_residual_dataset(
            input_dir=args.input,
            base_dir=base_dir,
            gt_dir=None,
            history_frames=history_frames,
            target_columns=target_columns,
            feature_mode=residual_feature_mode,
            heuristic_dir=heuristic_dir,
        )
        predicted_residuals = predict_torch_residual_mlp(
            model,
            dataset.features,
            checkpoint["input_mean"],
            checkpoint["input_std"],
            device_name,
            batch_size=args.batch_size,
        )
        output_frames = residuals_to_frames(
            dataset,
            predicted_residuals,
            alpha,
            target_columns=target_columns,
        )
        write_prediction_frames(output_frames, args.output)


if __name__ == "__main__":
    try:
        main()
    except (PyTorchRequiredError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

