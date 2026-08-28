from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_EXCLUDED_COLUMNS = {
    "#",
    "cycle",
    "stopped",
    "l_score",
    "l_pen_score",
    "r_score",
    "r_pen_score",
}


@dataclass(frozen=True)
class FeatureSelectionData:
    names: list[str]
    feature_names: list[str]
    x: np.ndarray
    y: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an exploratory chi2 + SelectFdr feature selection over tracking CSV files. "
            "This is a test utility, not part of the submission pipeline."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with input .tracking.csv files.")
    parser.add_argument(
        "--gt-dir",
        type=Path,
        help=(
            "Optional directory with matching ground-truth .tracking.csv files. "
            "If omitted, the target is read from --input-dir."
        ),
    )
    parser.add_argument(
        "--target-column",
        default="b_x",
        help="Numeric column used to derive class labels for chi2. Default: b_x.",
    )
    parser.add_argument(
        "--target-row",
        choices=("first", "last"),
        default="last",
        help="Target row to read from each target file before discretization. Default: last.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=5,
        help="Number of quantile bins used to convert the continuous target into classes.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="False discovery rate threshold passed to SelectFdr.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        help="Optional limit for quick tests.",
    )
    parser.add_argument(
        "--include-columns",
        nargs="+",
        help="Optional explicit feature columns. Defaults to numeric columns except basic identifiers/scores.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV path for the feature ranking report.",
    )
    return parser.parse_args()


def tracking_files(input_dir: Path, max_files: int | None = None) -> list[Path]:
    files = sorted(input_dir.rglob("*.tracking.csv"))
    return files if max_files is None else files[:max_files]


def numeric_feature_columns(df: pd.DataFrame, include_columns: list[str] | None) -> list[str]:
    if include_columns is not None:
        missing = [column for column in include_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing requested feature columns: {', '.join(missing)}")
        return include_columns

    numeric_columns = [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if column not in DEFAULT_EXCLUDED_COLUMNS
    ]
    if not numeric_columns:
        raise ValueError("No numeric feature columns found.")
    return numeric_columns


def target_value(df: pd.DataFrame, target_column: str, target_row: str) -> float:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")
    if df.empty:
        raise ValueError("Target dataframe is empty.")
    row = df.iloc[0] if target_row == "first" else df.iloc[-1]
    return float(row[target_column])


def load_feature_selection_data(
    input_dir: Path,
    gt_dir: Path | None,
    target_column: str,
    target_row: str,
    bins: int,
    max_files: int | None = None,
    include_columns: list[str] | None = None,
) -> FeatureSelectionData:
    files = tracking_files(input_dir, max_files)
    if not files:
        raise ValueError(f"No .tracking.csv files found in {input_dir}")

    names: list[str] = []
    x_rows: list[np.ndarray] = []
    y_values: list[float] = []
    feature_names: list[str] | None = None

    for input_file in files:
        input_df = pd.read_csv(input_file)
        if input_df.empty:
            continue

        if feature_names is None:
            feature_names = numeric_feature_columns(input_df, include_columns)

        target_file = gt_dir / input_file.name if gt_dir is not None else input_file
        if not target_file.exists():
            continue

        target_df = pd.read_csv(target_file)
        names.append(input_file.name)
        x_rows.append(input_df[feature_names].tail(1).to_numpy(dtype=np.float64).reshape(-1))
        y_values.append(target_value(target_df, target_column, target_row))

    if not x_rows or feature_names is None:
        raise ValueError("No usable feature rows were loaded.")

    y = discretize_target(np.array(y_values, dtype=np.float64), bins)
    return FeatureSelectionData(
        names=names,
        feature_names=feature_names,
        x=np.vstack(x_rows).astype(np.float64),
        y=y,
    )


def discretize_target(values: np.ndarray, bins: int) -> np.ndarray:
    if bins < 2:
        raise ValueError("bins must be at least 2.")

    ranked = pd.qcut(values, q=bins, labels=False, duplicates="drop")
    y = np.asarray(ranked, dtype=np.int64)
    if len(np.unique(y)) < 2:
        raise ValueError("Target discretization produced fewer than 2 classes.")
    return y


def non_negative_minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    minimum = np.nanmin(x, axis=0)
    maximum = np.nanmax(x, axis=0)
    span = maximum - minimum
    safe_span = np.where(span > 0.0, span, 1.0)
    scaled = (x - minimum) / safe_span
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


def selected_feature_names(feature_names: list[str], support: np.ndarray) -> list[str]:
    return [
        feature_name
        for feature_name, selected in zip(feature_names, support, strict=True)
        if bool(selected)
    ]


def fit_select_fdr_chi2(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    alpha: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    try:
        from sklearn.feature_selection import SelectFdr, chi2
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scikit-learn is required for SelectFdr/chi2. Install it with "
            "`python -m pip install scikit-learn`."
        ) from exc

    x_non_negative = non_negative_minmax(x)
    selector = SelectFdr(score_func=chi2, alpha=alpha)
    x_selected = selector.fit_transform(x_non_negative, y)

    report = pd.DataFrame(
        {
            "feature": feature_names,
            "score": selector.scores_,
            "p_value": selector.pvalues_,
            "selected": selector.get_support(),
        }
    ).sort_values(
        by=["selected", "p_value", "score"],
        ascending=[False, True, False],
        na_position="last",
    )
    return x_selected, report


def main() -> None:
    args = parse_args()
    dataset = load_feature_selection_data(
        input_dir=args.input_dir,
        gt_dir=args.gt_dir,
        target_column=args.target_column,
        target_row=args.target_row,
        bins=args.bins,
        max_files=args.max_files,
        include_columns=args.include_columns,
    )
    x_selected, report = fit_select_fdr_chi2(
        dataset.x,
        dataset.y,
        dataset.feature_names,
        args.alpha,
    )

    print(f"Files loaded: {len(dataset.names)}")
    print(f"Original feature shape X: {dataset.x.shape}")
    print(f"Selected feature shape after fit_transform(X, y): {x_selected.shape}")
    print(f"Target classes: {sorted(np.unique(dataset.y).tolist())}")
    print()
    print("Selected features:")
    selected = report[report["selected"]]
    if selected.empty:
        print("(none selected with this alpha)")
    else:
        print(selected.to_string(index=False))

    print()
    print("Top 30 ranked features:")
    print(report.head(30).to_string(index=False))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.output, index=False)
        print()
        print(f"Report written to: {args.output}")


if __name__ == "__main__":
    main()
