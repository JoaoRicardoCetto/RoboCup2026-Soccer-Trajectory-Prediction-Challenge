from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class PredictionConfig:
    name: str = "baseline"
    velocity_window: int = 8
    ball_velocity_weight: float = 0.65
    player_velocity_weight: float = 0.50
    ball_max_speed: float = 3.0
    player_max_speed: float = 1.2
    ball_decay: float = 0.94
    player_decay: float = 0.98
    ball_target_weight: float = 1.0
    ball_target_y_scale: float = 0.15
    ball_target_y_limit: float = 6.5
    focus_weight: float = 0.35
    focus_goal_margin: float = 2.0
    focus_x_limit: float = 51.5
    focus_y_target_weight: float = 0.75
    support_weight: float = 0.0
    support_min_x: float = 0.0
    support_goal_margin: float = 5.0
    support_y_target_weight: float = 0.50

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


BASELINE_CONFIG = PredictionConfig()

CONSERVATIVE_CONFIG = replace(
    BASELINE_CONFIG,
    name="conservative",
    ball_velocity_weight=0.55,
    player_velocity_weight=0.35,
    ball_decay=0.92,
    player_decay=0.96,
    ball_target_weight=0.90,
    focus_weight=0.25,
)

ATTACKING_CONFIG = replace(
    BASELINE_CONFIG,
    name="attacking",
    ball_velocity_weight=0.70,
    player_velocity_weight=0.55,
    ball_decay=0.96,
    player_decay=0.985,
    ball_target_weight=1.10,
    focus_weight=0.45,
    focus_y_target_weight=0.85,
)

EXAMPLE_TUNED_CONFIG = replace(
    BASELINE_CONFIG,
    name="example_tuned",
    velocity_window=12,
    player_velocity_weight=0.60,
    ball_decay=0.84,
    player_decay=0.99,
    ball_target_weight=0.50,
    ball_target_y_scale=0.10,
    focus_weight=0.50,
    support_weight=0.40,
    support_goal_margin=5.0,
    support_y_target_weight=0.50,
)

LOCAL_VALIDATION_TUNED_CONFIG = replace(
    BASELINE_CONFIG,
    name="local_validation_tuned",
    velocity_window=5,
    ball_velocity_weight=0.90,
    player_velocity_weight=0.35,
    ball_decay=0.62,
    player_decay=0.96,
    ball_target_weight=0.70,
    ball_target_y_scale=-0.22,
    focus_weight=0.20,
    support_weight=0.0,
)

PROFILES = {
    config.name: config
    for config in [
        BASELINE_CONFIG,
        CONSERVATIVE_CONFIG,
        ATTACKING_CONFIG,
        EXAMPLE_TUNED_CONFIG,
        LOCAL_VALIDATION_TUNED_CONFIG,
    ]
}


def profile_names() -> list[str]:
    return sorted(PROFILES)


def get_profile(name: str) -> PredictionConfig:
    try:
        return PROFILES[name]
    except KeyError as exc:
        allowed = ", ".join(profile_names())
        raise ValueError(f"Unknown profile '{name}'. Allowed profiles: {allowed}") from exc
