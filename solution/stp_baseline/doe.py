"""Utilities for the two-level full-factorial residual-MLP DoE."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


DOE_FACTOR_COLUMNS = [
    "history_frames",
    "hidden_size",
    "num_layers",
    "dropout",
    "residual_scale",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "endpoint_weight",
    "mse_weight",
]

DOE_FACTOR_LEVELS: dict[str, tuple[int | float, int | float]] = {
    "history_frames": (4, 8),
    "hidden_size": (128, 256),
    "num_layers": (2, 3),
    "dropout": (0.05, 0.10),
    "residual_scale": (0.14, 0.22),
    "batch_size": (32, 64),
    "learning_rate": (0.0004, 0.001),
    "weight_decay": (0.00005, 0.0005),
    "endpoint_weight": (0.08, 0.10),
    "mse_weight": (0.01, 0.02),
}

def generate_two_level_full_factorial_design(
    factor_levels: Mapping[str, tuple[int | float, int | float]],
) -> pd.DataFrame:
    """Generate every combination in a two-level factorial design.

    For ``n`` factors, the result contains exactly ``2**n`` configurations.
    The row order and configuration identifiers are deterministic.
    """

    factor_columns = list(factor_levels)
    configuration_count = 2 ** len(factor_columns)
    identifier_width = max(3, len(str(configuration_count)))
    rows: list[dict[str, int | float | str]] = []
    for index, level_indices in enumerate(product((0, 1), repeat=len(factor_columns)), start=1):
        row: dict[str, int | float | str] = {
            "configuration_id": f"doe-{index:0{identifier_width}d}"
        }
        for factor, level_index in zip(factor_columns, level_indices, strict=True):
            row[factor] = factor_levels[factor][level_index]
        rows.append(row)

    return pd.DataFrame(rows, columns=["configuration_id", *factor_columns])


def generate_full_factorial_design() -> pd.DataFrame:
    """Generate the ``2^10`` residual-MLP design with all interactions estimable."""

    return generate_two_level_full_factorial_design(DOE_FACTOR_LEVELS)


def read_doe_design(
    path: str | Path,
    *,
    validate_levels: bool = True,
) -> pd.DataFrame:
    """Read a DoE design and optionally enforce the original screening levels."""

    design_path = Path(path)
    if not design_path.is_file():
        raise ValueError(f"DoE design CSV not found: {design_path}")

    design = pd.read_csv(design_path)
    expected_columns = ["configuration_id", *DOE_FACTOR_COLUMNS]
    missing = [column for column in expected_columns if column not in design.columns]
    if missing:
        raise ValueError(f"DoE design is missing required columns: {missing}")
    if design["configuration_id"].isna().any() or not design["configuration_id"].astype(str).str.strip().all():
        raise ValueError("DoE design contains an empty configuration_id.")
    if design["configuration_id"].duplicated().any():
        raise ValueError("DoE design contains duplicate configuration_id values.")

    validated = design.loc[:, expected_columns].copy()
    validated["configuration_id"] = validated["configuration_id"].astype(str)
    for factor, levels in DOE_FACTOR_LEVELS.items():
        values = pd.to_numeric(validated[factor], errors="coerce")
        if values.isna().any():
            raise ValueError(f"DoE design contains a non-numeric value for {factor}.")
        if validate_levels:
            allowed = set(levels)
            observed = set(values.tolist())
            if not observed.issubset(allowed):
                raise ValueError(
                    f"DoE design contains unsupported values for {factor}: "
                    f"{sorted(observed - allowed)}; expected {sorted(allowed)}."
                )
        low, high = levels
        if isinstance(low, int) and isinstance(high, int):
            validated[factor] = values.astype(int)
        else:
            validated[factor] = values.astype(float)

    return validated


def expand_doe_runs(design: pd.DataFrame, seeds: Iterable[int]) -> pd.DataFrame:
    """Expand every configuration into one deterministic row per seed."""

    required = ["configuration_id", *DOE_FACTOR_COLUMNS]
    missing = [column for column in required if column not in design.columns]
    if missing:
        raise ValueError(f"Cannot expand a design missing columns: {missing}")

    seed_values = [int(seed) for seed in seeds]
    if not seed_values:
        raise ValueError("At least one seed is required for the DoE.")
    if len(seed_values) != len(set(seed_values)):
        raise ValueError("DoE seeds must be unique.")

    rows: list[dict[str, object]] = []
    for configuration in design.loc[:, required].to_dict("records"):
        configuration_id = str(configuration["configuration_id"])
        for seed in seed_values:
            rows.append(
                {
                    "run_id": f"{configuration_id}-seed-{seed}",
                    "configuration_id": configuration_id,
                    "seed": seed,
                    **{factor: configuration[factor] for factor in DOE_FACTOR_COLUMNS},
                }
            )

    runs = pd.DataFrame(rows, columns=["run_id", "configuration_id", "seed", *DOE_FACTOR_COLUMNS])
    if runs["run_id"].duplicated().any():
        raise ValueError("DoE expansion generated duplicate run_id values.")
    return runs


def aggregate_doe_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate completed seed repetitions by DoE configuration."""

    required = ["configuration_id", *DOE_FACTOR_COLUMNS, "validation_error"]
    missing = [column for column in required if column not in runs.columns]
    if missing:
        raise ValueError(f"Cannot aggregate runs missing columns: {missing}")

    completed = runs.copy()
    if "status" in completed.columns:
        completed = completed.loc[completed["status"] == "completed"].copy()
    if completed.empty:
        return pd.DataFrame(
            columns=[
                "configuration_id",
                *DOE_FACTOR_COLUMNS,
                "seed_count",
                "mean_validation_error",
                "std_validation_error",
            ]
        )

    completed["validation_error"] = pd.to_numeric(completed["validation_error"], errors="coerce")
    completed = completed.dropna(subset=["validation_error"])
    group_columns = ["configuration_id", *DOE_FACTOR_COLUMNS]
    aggregated = completed.groupby(group_columns, as_index=False, dropna=False).agg(
        seed_count=("validation_error", "count"),
        mean_validation_error=("validation_error", "mean"),
        std_validation_error=("validation_error", "std"),
        min_validation_error=("validation_error", "min"),
        max_validation_error=("validation_error", "max"),
    )

    for source, target in (
        ("final_validation_loss", "mean_final_validation_loss"),
        ("final_train_loss", "mean_final_train_loss"),
        ("best_epoch", "mean_best_epoch"),
        ("alpha", "mean_alpha"),
        ("baseline_error", "mean_baseline_error"),
    ):
        if source in completed.columns:
            values = completed.loc[:, [*group_columns, source]].copy()
            values[source] = pd.to_numeric(values[source], errors="coerce")
            means = values.groupby(group_columns, as_index=False, dropna=False)[source].mean()
            aggregated = aggregated.merge(
                means.rename(columns={source: target}),
                on=group_columns,
                how="left",
            )

    return aggregated.sort_values(
        ["mean_validation_error", "configuration_id"],
        ascending=[True, True],
        ignore_index=True,
    )
