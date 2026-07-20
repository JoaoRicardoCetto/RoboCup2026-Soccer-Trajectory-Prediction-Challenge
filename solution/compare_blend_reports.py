from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ObjectSummary:
    name: str
    average_error: float
    endpoint_error: float


@dataclass(frozen=True)
class ReportSummary:
    label: str
    path: Path
    weights: dict[str, float]
    overall_error: float
    endpoint_error: float
    objects: list[ObjectSummary]


WEIGHT_RE = re.compile(r"^- (.+) candidate weight: `([0-9.]+)`$")
OVERALL_RE = re.compile(r"^- Overall average error: `([0-9.]+)`$")
ENDPOINT_RE = re.compile(r"^- Endpoint error: `([0-9.]+)`$")
OBJECT_RE = re.compile(r"^\| `([^`]+)` \| ([0-9.]+) \| ([0-9.]+) \|$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare generated blend sweep markdown reports side by side."
    )
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Report to compare. Example: original=.agent/blend.md",
    )
    parser.add_argument("--output", type=Path, help="Optional markdown output path.")
    parser.add_argument("--top-objects", type=int, default=5)
    return parser.parse_args()


def parse_report_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Invalid report '{raw}'. Expected LABEL=PATH.")
    label, raw_path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Invalid report '{raw}': label is empty.")
    return label, Path(raw_path)


def parse_report(label: str, path: Path) -> ReportSummary:
    weights: dict[str, float] = {}
    overall_error: float | None = None
    endpoint_error: float | None = None
    objects: list[ObjectSummary] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if match := WEIGHT_RE.match(line):
            weights[match.group(1)] = float(match.group(2))
            continue
        if match := OVERALL_RE.match(line):
            overall_error = float(match.group(1))
            continue
        if match := ENDPOINT_RE.match(line):
            endpoint_error = float(match.group(1))
            continue
        if match := OBJECT_RE.match(line):
            objects.append(
                ObjectSummary(
                    name=match.group(1),
                    average_error=float(match.group(2)),
                    endpoint_error=float(match.group(3)),
                )
            )

    if overall_error is None:
        raise ValueError(f"{path} does not include an overall average error.")
    if endpoint_error is None:
        raise ValueError(f"{path} does not include an endpoint error.")
    if not weights:
        raise ValueError(f"{path} does not include candidate weights.")

    return ReportSummary(
        label=label,
        path=path,
        weights=weights,
        overall_error=overall_error,
        endpoint_error=endpoint_error,
        objects=objects,
    )


def format_weights(weights: dict[str, float]) -> str:
    return ", ".join(
        f"{name}={value:.3f}"
        for name, value in sorted(weights.items())
    )


def build_comparison_report(summaries: list[ReportSummary], top_objects: int) -> str:
    lines = [
        "# Blend Report Comparison",
        "",
        "## Summary",
        "",
        "| Report | Overall Average Error | Endpoint Error | Best Weights | Source |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary.label} | {summary.overall_error:.4f} | "
            f"{summary.endpoint_error:.4f} | {format_weights(summary.weights)} | "
            f"`{summary.path}` |"
        )

    lines.extend(["", "## Top Object Errors", ""])
    for summary in summaries:
        lines.extend(
            [
                f"### {summary.label}",
                "",
                "| Object | Average Error | Endpoint Error |",
                "| --- | ---: | ---: |",
            ]
        )
        for object_summary in sorted(
            summary.objects,
            key=lambda item: item.average_error,
            reverse=True,
        )[:top_objects]:
            lines.append(
                f"| `{object_summary.name}` | {object_summary.average_error:.4f} | "
                f"{object_summary.endpoint_error:.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    summaries = [
        parse_report(label, path)
        for label, path in (parse_report_arg(raw) for raw in args.report)
    ]
    report = build_comparison_report(summaries, args.top_objects)
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
