from __future__ import annotations

from typing import Iterable

from .constants import LEFT_PLAYERS, RIGHT_PLAYERS


def tracking_prefixes(columns: Iterable[str]) -> list[str]:
    column_set = set(columns)
    prefixes: list[str] = []

    for prefix in LEFT_PLAYERS + RIGHT_PLAYERS + ["b"]:
        if f"{prefix}_x" in column_set and f"{prefix}_y" in column_set:
            prefixes.append(prefix)

    return prefixes


def evaluated_columns() -> list[str]:
    columns: list[str] = []
    for player in LEFT_PLAYERS:
        columns.extend([f"{player}_x", f"{player}_y"])
    columns.extend(["b_x", "b_y"])
    return columns

