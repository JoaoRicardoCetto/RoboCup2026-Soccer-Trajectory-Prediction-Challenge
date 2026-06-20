from __future__ import annotations

import numpy as np


def smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def limit_vector(vx: float, vy: float, max_speed: float) -> tuple[float, float]:
    speed = float(np.hypot(vx, vy))
    if speed <= max_speed or speed == 0.0:
        return vx, vy
    scale = max_speed / speed
    return vx * scale, vy * scale


def decayed_factor(step: int, decay: float) -> float:
    if decay == 1.0:
        return float(step)
    return (1.0 - decay**step) / (1.0 - decay)


def weighted_average(values: np.ndarray) -> np.ndarray:
    weights = np.linspace(1.0, 2.0, len(values))
    return np.average(values, axis=0, weights=weights)

