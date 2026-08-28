from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TorchResidualMLPGridConfig:
    history_frames: int
    hidden_size: int
    num_layers: int
    dropout: float
    residual_scale: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    endpoint_weight: float
    mse_weight: float
    seed: int

    def short_name(self) -> str:
        return (
            f"h{self.hidden_size}"
            f"-l{self.num_layers}"
            f"-hist{self.history_frames}"
            f"-drop{format_float_token(self.dropout)}"
            f"-lr{format_float_token(self.learning_rate)}"
            f"-wd{format_float_token(self.weight_decay)}"
            f"-rs{format_float_token(self.residual_scale)}"
            f"-seed{self.seed}"
        )

    def summary(self) -> str:
        return ", ".join(f"{key}={value}" for key, value in asdict(self).items())

    def metadata(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class GridSearchResult:
    run_index: int
    config: TorchResidualMLPGridConfig
    alpha: float
    final_train_loss: float
    validation_error: float
    final_validation_loss: float
    best_epoch: int
    model_path: Path | None


def format_float_token(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def require_values(name: str, values: Iterable[object]) -> tuple[object, ...]:
    materialized = tuple(values)
    if not materialized:
        raise ValueError(f"{name} must contain at least one value.")
    return materialized


def expand_torch_residual_grid(
    *,
    history_frames: Iterable[int],
    hidden_sizes: Iterable[int],
    num_layers: Iterable[int],
    dropouts: Iterable[float],
    residual_scales: Iterable[float],
    batch_sizes: Iterable[int],
    learning_rates: Iterable[float],
    weight_decays: Iterable[float],
    endpoint_weights: Iterable[float],
    mse_weights: Iterable[float],
    seeds: Iterable[int],
) -> list[TorchResidualMLPGridConfig]:
    dimensions = {
        "history_frames": require_values("history_frames", history_frames),
        "hidden_sizes": require_values("hidden_sizes", hidden_sizes),
        "num_layers": require_values("num_layers", num_layers),
        "dropouts": require_values("dropouts", dropouts),
        "residual_scales": require_values("residual_scales", residual_scales),
        "batch_sizes": require_values("batch_sizes", batch_sizes),
        "learning_rates": require_values("learning_rates", learning_rates),
        "weight_decays": require_values("weight_decays", weight_decays),
        "endpoint_weights": require_values("endpoint_weights", endpoint_weights),
        "mse_weights": require_values("mse_weights", mse_weights),
        "seeds": require_values("seeds", seeds),
    }

    return [
        TorchResidualMLPGridConfig(
            history_frames=history_frame,
            hidden_size=hidden_size,
            num_layers=layer_count,
            dropout=dropout,
            residual_scale=residual_scale,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            endpoint_weight=endpoint_weight,
            mse_weight=mse_weight,
            seed=seed,
        )
        for (
            history_frame,
            hidden_size,
            layer_count,
            dropout,
            residual_scale,
            batch_size,
            learning_rate,
            weight_decay,
            endpoint_weight,
            mse_weight,
            seed,
        ) in product(
            dimensions["history_frames"],
            dimensions["hidden_sizes"],
            dimensions["num_layers"],
            dimensions["dropouts"],
            dimensions["residual_scales"],
            dimensions["batch_sizes"],
            dimensions["learning_rates"],
            dimensions["weight_decays"],
            dimensions["endpoint_weights"],
            dimensions["mse_weights"],
            dimensions["seeds"],
        )
    ]


def rank_grid_results(results: Iterable[GridSearchResult]) -> list[GridSearchResult]:
    return sorted(
        results,
        key=lambda result: (
            result.validation_error,
            result.final_validation_loss,
            result.run_index,
        ),
    )


def build_grid_report(
    results: Iterable[GridSearchResult],
    baseline_error: float | None,
) -> str:
    ranked = rank_grid_results(results)
    if not ranked:
        raise ValueError("At least one grid search result is required.")

    best = ranked[0]
    lines = [
        "# Torch Residual MLP Grid Search Report",
        "",
        f"- Runs: `{len(ranked)}`",
    ]
    if baseline_error is not None:
        lines.append(f"- Baseline validation error: `{baseline_error:.4f}`")
    lines.extend(
        [
            f"- Best validation error: `{best.validation_error:.4f}`",
            f"- Best alpha: `{best.alpha:.3f}`",
            f"- Best config: `{best.config.summary()}`",
        ]
    )
    if best.model_path is not None:
        lines.append(f"- Best model path: `{best.model_path}`")

    lines.extend(
        [
            "",
            "| Run | Validation Error | Alpha | Final Val Loss | Final Train Loss | Best Epoch | Config | Model |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for result in ranked:
        model_path = "" if result.model_path is None else str(result.model_path)
        lines.append(
            "| "
            f"{result.run_index} | "
            f"{result.validation_error:.4f} | "
            f"{result.alpha:.3f} | "
            f"{result.final_validation_loss:.6f} | "
            f"{result.final_train_loss:.6f} | "
            f"{result.best_epoch} | "
            f"{result.config.summary()} | "
            f"{model_path} |"
        )
    return "\n".join(lines)
