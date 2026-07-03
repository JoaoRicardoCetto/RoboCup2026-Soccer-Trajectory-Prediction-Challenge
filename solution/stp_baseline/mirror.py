from __future__ import annotations

import re

import pandas as pd

from .constants import LEFT_PLAYERS, RIGHT_PLAYERS

_PLAYER_FIELDS = ("t", "x", "y", "vx", "vy", "body", "neck", "vwidth", "stamina")
_X_SUFFIXES = ("x", "vx")
_ANGLE_SUFFIXES = ("body", "neck")

_SIDE_SUFFIX_RE = re.compile(r"^(?P<base>[a-z_]+)_(?P<side>l|r)$")


def mirror_playmode(value: object) -> object:
    if not isinstance(value, str):
        return value
    match = _SIDE_SUFFIX_RE.match(value)
    if not match:
        return value
    swapped_side = "r" if match.group("side") == "l" else "l"
    return f"{match.group('base')}_{swapped_side}"


def _mirror_angle(series: pd.Series) -> pd.Series:
    mirrored = 180.0 - series
    return ((mirrored + 180.0) % 360.0) - 180.0


def mirror_tracking_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror a tracking dataframe across the pitch centerline.

    A goal scored by the right side (``goal_r``) is geometrically identical
    to a left-side goal (``goal_l``) once the field is mirrored left-right
    and the team roles are swapped. This turns otherwise-discarded goal_r
    match segments into additional, non-synthetic goal_l training scenes.
    """
    mirrored = df.copy()

    if "playmode" in mirrored.columns:
        mirrored["playmode"] = mirrored["playmode"].apply(mirror_playmode)

    for meta in ("name", "score", "pen_score"):
        left_col, right_col = f"l_{meta}", f"r_{meta}"
        if left_col in mirrored.columns and right_col in mirrored.columns:
            mirrored[left_col], mirrored[right_col] = (
                df[right_col].copy(),
                df[left_col].copy(),
            )

    for left_player, right_player in zip(LEFT_PLAYERS, RIGHT_PLAYERS):
        for field in _PLAYER_FIELDS:
            left_col = f"{left_player}_{field}"
            right_col = f"{right_player}_{field}"
            if left_col in mirrored.columns and right_col in mirrored.columns:
                mirrored[left_col], mirrored[right_col] = (
                    df[right_col].copy(),
                    df[left_col].copy(),
                )

    for prefix in LEFT_PLAYERS + RIGHT_PLAYERS + ["b"]:
        for suffix in _X_SUFFIXES:
            column = f"{prefix}_{suffix}"
            if column in mirrored.columns:
                mirrored[column] = -mirrored[column]
        for suffix in _ANGLE_SUFFIXES:
            column = f"{prefix}_{suffix}"
            if column in mirrored.columns:
                mirrored[column] = _mirror_angle(mirrored[column])

    return mirrored
