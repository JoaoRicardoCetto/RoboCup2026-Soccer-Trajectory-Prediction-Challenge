from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from stp_baseline.evaluation import read_tracking_frames, validate_submission
from stp_baseline.schema import evaluated_columns

ROLE_GROUPS = {
    "goalkeeper": ("l1",),
    "defense_low_error": ("l2", "l3", "l4", "l5", "l6"),
    "attacking_support": ("l7", "l8", "l9", "l10", "l11"),
    "ball": ("b",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report frame-level trajectory errors for a validated submission."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input test-data directory.")
    parser.add_argument("--submit", type=Path, required=True, help="Submission directory.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth directory.")
    parser.add_argument("--output", type=Path, help="Optional markdown report path.")
    parser.add_argument("--csv-output", type=Path, help="Optional per-frame/object CSV path.")
    parser.add_argument("--svg-output", type=Path, help="Optional SVG chart path.")
    return parser.parse_args()


def evaluated_objects() -> list[str]:
    return [column[:-2] for column in evaluated_columns()[0::2]]


def object_roles() -> dict[str, str]:
    return {
        object_name: role
        for role, objects in ROLE_GROUPS.items()
        for object_name in objects
    }


def build_error_rows(gt_dir: Path, submit_dir: Path) -> pd.DataFrame:
    gt_frames = read_tracking_frames(gt_dir)
    submit_frames = read_tracking_frames(submit_dir)
    names = sorted(set(gt_frames) & set(submit_frames))
    rows = []

    for name in names:
        gt_df = gt_frames[name]
        submit_df = submit_frames[name]
        common_cycles = submit_df.index.intersection(gt_df.index)
        aligned_gt = gt_df.loc[common_cycles]
        aligned_submit = submit_df.loc[common_cycles]

        for frame_idx, cycle in enumerate(common_cycles, start=1):
            for object_name in evaluated_objects():
                dx = float(
                    aligned_submit.loc[cycle, f"{object_name}_x"]
                    - aligned_gt.loc[cycle, f"{object_name}_x"]
                )
                dy = float(
                    aligned_submit.loc[cycle, f"{object_name}_y"]
                    - aligned_gt.loc[cycle, f"{object_name}_y"]
                )
                rows.append(
                    {
                        "file": name,
                        "frame": frame_idx,
                        "cycle": int(cycle),
                        "object": object_name,
                        "role": object_roles()[object_name],
                        "distance": math.hypot(dx, dy),
                    }
                )

    return pd.DataFrame(rows)


def summarize_windows(errors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, start, end in (("1-10", 1, 10), ("11-20", 11, 20), ("21-30", 21, 30)):
        mask = errors["frame"].between(start, end)
        rows.append(
            {
                "window": label,
                "overall": float(errors.loc[mask, "distance"].mean()),
                "ball": float(
                    errors.loc[mask & (errors["object"] == "b"), "distance"].mean()
                ),
                "players": float(
                    errors.loc[mask & (errors["object"] != "b"), "distance"].mean()
                ),
            }
        )

    frame_mean = errors.groupby("frame")["distance"].mean()
    peak_frame = int(frame_mean.idxmax())
    peak_mask = errors["frame"] == peak_frame
    rows.append(
        {
            "window": f"peak frame {peak_frame}",
            "overall": float(errors.loc[peak_mask, "distance"].mean()),
            "ball": float(
                errors.loc[peak_mask & (errors["object"] == "b"), "distance"].mean()
            ),
            "players": float(
                errors.loc[peak_mask & (errors["object"] != "b"), "distance"].mean()
            ),
        }
    )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> list[str]:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" if df[column].dtype == object else "---:" for column in columns) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_svg_chart(errors: pd.DataFrame, path: Path) -> None:
    frame_mean = errors.groupby("frame")["distance"].mean().reset_index()
    ball_mean = errors[errors["object"] == "b"].groupby("frame")["distance"].mean().reset_index()
    player_mean = (
        errors[errors["object"] != "b"].groupby("frame")["distance"].mean().reset_index()
    )
    series = {
        "overall": (frame_mean, "#1f77b4"),
        "ball": (ball_mean, "#d62728"),
        "players": (player_mean, "#2ca02c"),
    }

    width = 900
    height = 360
    margin = 46
    max_y = max(float(df["distance"].max()) for df, _ in series.values()) * 1.05
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin}" y1="{height - margin}" x2="{width - margin}" '
        f'y2="{height - margin}" stroke="#333"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" '
        f'stroke="#333"/>',
    ]

    for tick in range(5, 31, 5):
        x = margin + (tick - 1) / 29 * (width - 2 * margin)
        lines.append(
            f'<text x="{x:.1f}" y="{height - margin + 22}" font-size="12" '
            f'text-anchor="middle">{tick}</text>'
        )
    for ytick in np.linspace(0, max_y, 5):
        y = height - margin - ytick / max_y * (height - 2 * margin)
        lines.append(f'<line x1="{margin - 4}" y1="{y:.1f}" x2="{margin}" y2="{y:.1f}" stroke="#333"/>')
        lines.append(
            f'<text x="{margin - 8}" y="{y + 4:.1f}" font-size="12" '
            f'text-anchor="end">{ytick:.1f}</text>'
        )

    for label, (df, color) in series.items():
        points = []
        for _, row in df.sort_values("frame").iterrows():
            x = margin + (float(row["frame"]) - 1.0) / 29.0 * (width - 2 * margin)
            y = height - margin - float(row["distance"]) / max_y * (height - 2 * margin)
            points.append(f"{x:.1f},{y:.1f}")
        lines.append(
            f'<polyline points="{" ".join(points)}" fill="none" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )

    lines.append(
        f'<text x="{width / 2}" y="24" font-size="16" text-anchor="middle">'
        "Mean Error By Predicted Frame</text>"
    )
    legend_x = width - 170
    for idx, (label, (_, color)) in enumerate(series.items()):
        y = 48 + idx * 22
        lines.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 30}" y2="{y}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{legend_x + 38}" y="{y + 4}" font-size="12">{label}</text>')
    lines.append("</svg>")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_report(input_dir: Path, submit_dir: Path, gt_dir: Path, errors: pd.DataFrame) -> str:
    validation = validate_submission(input_dir, submit_dir)
    window_summary = summarize_windows(errors)
    role_summary = (
        errors.groupby("role")["distance"]
        .mean()
        .reset_index()
        .sort_values("distance", ascending=False)
    )
    object_summary = (
        errors.groupby(["object", "role"])["distance"]
        .mean()
        .reset_index()
        .sort_values("distance", ascending=False)
    )

    lines = [
        "# Frame Error Report",
        "",
        f"- Input directory: `{input_dir}`",
        f"- Submission directory: `{submit_dir}`",
        f"- Ground truth directory: `{gt_dir}`",
        f"- Validation: {'passed' if validation.ok else 'failed'}",
        f"- Overall average error: `{errors['distance'].mean():.4f}`",
        "",
        "## Frame Windows",
        "",
        *markdown_table(window_summary, ["window", "overall", "ball", "players"]),
        "",
        "## Role Breakdown",
        "",
        *markdown_table(role_summary, ["role", "distance"]),
        "",
        "## Object Breakdown",
        "",
        *markdown_table(object_summary, ["object", "role", "distance"]),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    errors = build_error_rows(args.gt, args.submit)
    report = build_report(args.input, args.submit, args.gt, errors)
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    if args.csv_output:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        errors.to_csv(args.csv_output, index=False)
    if args.svg_output:
        write_svg_chart(errors, args.svg_output)


if __name__ == "__main__":
    main()

