from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import PREDICT_FRAMES
from .schema import evaluated_columns


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    issues: list[str]
    files: list[str]


@dataclass(frozen=True)
class SceneScore:
    filename: str
    average_error: float
    endpoint_error: float
    object_scores: list["ObjectScore"]


@dataclass(frozen=True)
class ObjectScore:
    name: str
    average_error: float
    endpoint_error: float


@dataclass(frozen=True)
class EvaluationResult:
    scores: list[SceneScore]

    @property
    def overall_average_error(self) -> float | None:
        if not self.scores:
            return None
        return float(np.mean([score.average_error for score in self.scores]))

    @property
    def object_scores(self) -> list[ObjectScore]:
        if not self.scores:
            return []

        object_names = [score.name for score in self.scores[0].object_scores]
        aggregated: list[ObjectScore] = []
        for name in object_names:
            matching = [
                object_score
                for scene in self.scores
                for object_score in scene.object_scores
                if object_score.name == name
            ]
            aggregated.append(
                ObjectScore(
                    name=name,
                    average_error=float(np.mean([score.average_error for score in matching])),
                    endpoint_error=float(np.mean([score.endpoint_error for score in matching])),
                )
            )
        return aggregated


def tracking_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.tracking.csv"))


def read_tracking_frames(folder: Path) -> dict[str, pd.DataFrame]:
    return {
        path.name: pd.read_csv(path, index_col="#")
        for path in tracking_files(folder)
    }


def validate_submission(
    input_dir: Path,
    submit_dir: Path,
    frames: int = PREDICT_FRAMES,
) -> ValidationResult:
    return validate_submission_frames(read_tracking_frames(input_dir), submit_dir, frames)


def validate_submission_frames(
    input_frames: dict[str, pd.DataFrame],
    submit_dir: Path,
    frames: int = PREDICT_FRAMES,
) -> ValidationResult:
    issues: list[str] = []
    submit_files = tracking_files(submit_dir)

    input_names = set(input_frames)
    submit_names = {path.name for path in submit_files}

    missing = sorted(input_names - submit_names)
    extra = sorted(submit_names - input_names)
    if missing:
        issues.append(f"Missing submission files: {', '.join(missing)}")
    if extra:
        issues.append(f"Extra submission files: {', '.join(extra)}")

    required_columns = evaluated_columns()

    for filename, input_df in input_frames.items():
        submit_path = submit_dir / filename
        if not submit_path.exists():
            continue

        submit_df = pd.read_csv(submit_path, index_col="#")

        missing_columns = [col for col in required_columns if col not in submit_df.columns]
        if missing_columns:
            issues.append(f"{submit_path.name}: missing columns {missing_columns}")
            continue

        if len(submit_df) != frames:
            issues.append(f"{submit_path.name}: expected {frames} rows, found {len(submit_df)}")

        last_index = int(input_df.index[-1])
        expected_index = list(range(last_index + 1, last_index + frames + 1))
        actual_index = [int(value) for value in submit_df.index.tolist()]
        if actual_index != expected_index:
            issues.append(
                f"{submit_path.name}: expected # range "
                f"{expected_index[0]}-{expected_index[-1]}, found "
                f"{actual_index[0]}-{actual_index[-1]}"
            )

        values = submit_df[required_columns].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            issues.append(f"{submit_path.name}: evaluated columns contain non-finite values")

    return ValidationResult(ok=not issues, issues=issues, files=sorted(submit_names))


def compute_scene_score(
    filename: str,
    submit_df: pd.DataFrame,
    gt_df: pd.DataFrame,
) -> SceneScore:
    columns = evaluated_columns()
    common_cycles = submit_df.index.intersection(gt_df.index)
    aligned_submit = submit_df.loc[common_cycles]
    aligned_gt = gt_df.loc[common_cycles]

    errors: list[np.ndarray] = []
    endpoint_errors: list[float] = []
    object_scores: list[ObjectScore] = []

    for idx in range(0, len(columns), 2):
        x_col = columns[idx]
        y_col = columns[idx + 1]
        object_name = x_col[:-2]
        x_pred = aligned_submit[x_col].to_numpy(dtype=float)
        y_pred = aligned_submit[y_col].to_numpy(dtype=float)
        x_gt = aligned_gt[x_col].to_numpy(dtype=float)
        y_gt = aligned_gt[y_col].to_numpy(dtype=float)
        distances = np.sqrt((x_pred - x_gt) ** 2 + (y_pred - y_gt) ** 2)
        errors.append(distances)
        endpoint_error = float(distances[-1])
        endpoint_errors.append(endpoint_error)
        object_scores.append(
            ObjectScore(
                name=object_name,
                average_error=float(np.mean(distances)),
                endpoint_error=endpoint_error,
            )
        )

    return SceneScore(
        filename=filename,
        average_error=float(np.mean(np.concatenate(errors))),
        endpoint_error=float(np.mean(endpoint_errors)),
        object_scores=object_scores,
    )


def evaluate_submission(
    gt_dir: Path,
    submit_dir: Path,
) -> EvaluationResult:
    return evaluate_submission_frames(read_tracking_frames(gt_dir), submit_dir)


def evaluate_submission_frames(
    gt_frames: dict[str, pd.DataFrame],
    submit_dir: Path,
) -> EvaluationResult:
    scores: list[SceneScore] = []
    submit_paths = {path.name: path for path in tracking_files(submit_dir)}

    for filename, gt_df in gt_frames.items():
        submit_path = submit_paths.get(filename)
        if submit_path is None:
            continue

        submit_df = pd.read_csv(submit_path, index_col="#")
        scores.append(compute_scene_score(filename, submit_df, gt_df))

    return EvaluationResult(scores=scores)


def build_markdown_report(
    input_dir: Path,
    submit_dir: Path,
    validation: ValidationResult,
    evaluation: EvaluationResult | None,
) -> str:
    lines = [
        "# Challenge Results Report",
        "",
        f"- Input directory: `{input_dir}`",
        f"- Submission directory: `{submit_dir}`",
        f"- Validation: {'passed' if validation.ok else 'failed'}",
        f"- Submission files: {len(validation.files)}",
    ]

    if validation.issues:
        lines.append("")
        lines.append("## Validation Issues")
        for issue in validation.issues:
            lines.append(f"- {issue}")

    if evaluation is not None:
        lines.append("")
        lines.append("## Evaluation")
        overall = evaluation.overall_average_error
        if overall is None:
            lines.append("- No matching ground-truth tracking files were found.")
        else:
            lines.append(f"- Overall average error: `{overall:.4f}`")
            lines.append("")
            lines.append("| File | Average Error | Endpoint Error |")
            lines.append("| --- | ---: | ---: |")
            for score in evaluation.scores:
                lines.append(
                    f"| `{score.filename}` | {score.average_error:.4f} | "
                    f"{score.endpoint_error:.4f} |"
                )

            object_scores = sorted(
                evaluation.object_scores,
                key=lambda object_score: object_score.average_error,
                reverse=True,
            )
            lines.append("")
            lines.append("## Object Error Breakdown")
            lines.append("")
            lines.append("| Object | Average Error | Endpoint Error |")
            lines.append("| --- | ---: | ---: |")
            for object_score in object_scores:
                lines.append(
                    f"| `{object_score.name}` | {object_score.average_error:.4f} | "
                    f"{object_score.endpoint_error:.4f} |"
                )
    else:
        lines.append("")
        lines.append("## Evaluation")
        lines.append("- Ground truth was not provided for this submission set.")

    lines.append("")
    return "\n".join(lines)

