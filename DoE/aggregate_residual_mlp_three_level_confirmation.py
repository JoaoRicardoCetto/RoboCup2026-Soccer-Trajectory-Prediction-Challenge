"""Merge screening and extended-seed results for confirmed DoE candidates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from stp_baseline.doe import aggregate_doe_runs


def aggregate_confirmation(
    screening_runs: pd.DataFrame,
    confirmation_runs: pd.DataFrame,
    expected_seed_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for name, dataframe in (("screening", screening_runs), ("confirmation", confirmation_runs)):
        required = {"run_id", "configuration_id", "seed", "validation_error"}
        missing = sorted(required - set(dataframe.columns))
        if missing:
            raise ValueError(f"{name} runs are missing columns: {missing}")
        if dataframe["run_id"].duplicated().any():
            raise ValueError(f"{name} runs contain duplicate run_id values.")

    candidates = set(confirmation_runs["configuration_id"].astype(str))
    screening_candidates = screening_runs.loc[
        screening_runs["configuration_id"].astype(str).isin(candidates)
    ].copy()
    confirmation_candidates = confirmation_runs.loc[
        confirmation_runs["configuration_id"].astype(str).isin(candidates)
    ].copy()
    combined = pd.concat([screening_candidates, confirmation_candidates], ignore_index=True)
    if combined["run_id"].duplicated().any():
        raise ValueError("Combined runs contain duplicate run_id values.")

    candidate_runs = combined.copy()
    summary = aggregate_doe_runs(candidate_runs)
    selection_summary = aggregate_doe_runs(screening_candidates).rename(
        columns={
            "seed_count": "selection_seed_count",
            "mean_validation_error": "selection_mean_validation_error",
            "std_validation_error": "selection_std_validation_error",
            "min_validation_error": "selection_min_validation_error",
            "max_validation_error": "selection_max_validation_error",
        }
    )
    confirmation_summary = aggregate_doe_runs(confirmation_candidates).rename(
        columns={
            "seed_count": "confirmation_seed_count",
            "mean_validation_error": "confirmation_mean_validation_error",
            "std_validation_error": "confirmation_std_validation_error",
            "min_validation_error": "confirmation_min_validation_error",
            "max_validation_error": "confirmation_max_validation_error",
        }
    )
    summary = summary.merge(
        selection_summary[
            [
                "configuration_id",
                "selection_seed_count",
                "selection_mean_validation_error",
                "selection_std_validation_error",
                "selection_min_validation_error",
                "selection_max_validation_error",
            ]
        ],
        on="configuration_id",
        how="left",
    ).merge(
        confirmation_summary[
            [
                "configuration_id",
                "confirmation_seed_count",
                "confirmation_mean_validation_error",
                "confirmation_std_validation_error",
                "confirmation_min_validation_error",
                "confirmation_max_validation_error",
            ]
        ],
        on="configuration_id",
        how="left",
    )
    invalid = summary.loc[summary["seed_count"] != expected_seed_count, "configuration_id"].tolist()
    if invalid:
        raise ValueError(
            f"Confirmed configurations must have exactly {expected_seed_count} completed seeds: {invalid}"
        )
    return candidate_runs, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate ten-seed confirmation results.")
    parser.add_argument("--screening-runs", type=Path, required=True)
    parser.add_argument("--confirmation-runs", type=Path, required=True)
    parser.add_argument("--output-runs", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--expected-seed-count", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs, summary = aggregate_confirmation(
        pd.read_csv(args.screening_runs),
        pd.read_csv(args.confirmation_runs),
        args.expected_seed_count,
    )
    args.output_runs.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_runs, index=False)
    summary.to_csv(args.output_summary, index=False)
    print(f"Wrote {len(runs)} confirmed runs and {len(summary)} confirmed configurations.")


if __name__ == "__main__":
    main()
