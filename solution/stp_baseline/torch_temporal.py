from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import PREDICT_FRAMES
from .evaluation import EvaluationResult, compute_scene_score, read_tracking_frames
from .neural_residual import coordinate_scales, residuals_to_frames
from .schema import evaluated_columns


class PyTorchRequiredError(RuntimeError):
    pass


def import_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ModuleNotFoundError as exc:
        raise PyTorchRequiredError(
            "PyTorch is required for this experiment. Install it with "
            "`python -m pip install torch` or use the NumPy residual pipeline."
        ) from exc
    return torch, nn, DataLoader, TensorDataset


@dataclass(frozen=True)
class TemporalDataset:
    names: list[str]
    history: np.ndarray
    base_future: np.ndarray
    residuals: np.ndarray | None
    base_frames: dict[str, pd.DataFrame]
    history_columns: list[str]
    target_columns: list[str]


@dataclass(frozen=True)
class TorchTrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


def normalized_history_sequence(
    input_df: pd.DataFrame,
    history_frames: int,
    history_columns: list[str] | None = None,
) -> np.ndarray:
    columns = evaluated_columns() if history_columns is None else history_columns
    scales = coordinate_scales(columns)
    history = input_df[columns].tail(history_frames).to_numpy(dtype=np.float32)

    if len(history) < history_frames:
        first_row = history[:1]
        padding = np.repeat(first_row, history_frames - len(history), axis=0)
        history = np.vstack([padding, history])

    return (history / scales).astype(np.float32)


def normalized_future_sequence(
    df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
    target_columns: list[str] | None = None,
) -> np.ndarray:
    columns = evaluated_columns() if target_columns is None else target_columns
    return (df[columns].head(frames).to_numpy(dtype=np.float32) / coordinate_scales(columns)).astype(
        np.float32
    )


def residual_sequence(
    gt_df: pd.DataFrame,
    base_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
    target_columns: list[str] | None = None,
) -> np.ndarray:
    columns = evaluated_columns() if target_columns is None else target_columns
    scales = coordinate_scales(columns)
    gt_values = gt_df[columns].head(frames).to_numpy(dtype=np.float32)
    base_values = base_df[columns].head(frames).to_numpy(dtype=np.float32)
    return ((gt_values - base_values) / scales).astype(np.float32)


def build_temporal_dataset(
    input_dir: Path,
    base_dir: Path,
    gt_dir: Path | None,
    history_frames: int,
    target_columns: list[str] | None = None,
    history_columns: list[str] | None = None,
    frames: int = PREDICT_FRAMES,
) -> TemporalDataset:
    input_frames = read_tracking_frames(input_dir)
    base_frames = read_tracking_frames(base_dir)
    gt_frames = read_tracking_frames(gt_dir) if gt_dir is not None else None
    names = sorted(input_frames)
    resolved_target_columns = evaluated_columns() if target_columns is None else target_columns
    resolved_history_columns = evaluated_columns() if history_columns is None else history_columns

    history = []
    base_future = []
    residuals = []
    for name in names:
        history.append(
            normalized_history_sequence(input_frames[name], history_frames, resolved_history_columns)
        )
        base_future.append(
            normalized_future_sequence(base_frames[name], frames, resolved_target_columns)
        )
        if gt_frames is not None:
            residuals.append(
                residual_sequence(gt_frames[name], base_frames[name], frames, resolved_target_columns)
            )

    residual_array = np.stack(residuals).astype(np.float32) if residuals else None
    return TemporalDataset(
        names=names,
        history=np.stack(history).astype(np.float32),
        base_future=np.stack(base_future).astype(np.float32),
        residuals=residual_array,
        base_frames=base_frames,
        history_columns=resolved_history_columns,
        target_columns=resolved_target_columns,
    )


def make_temporal_model(
    history_size: int,
    target_size: int,
    hidden_size: int,
    dropout: float,
    model_kind: str = "gru",
    num_layers: int = 2,
    num_heads: int = 4,
):
    torch, nn, _, _ = import_torch()

    class TemporalGRUResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.GRU(
                input_size=history_size,
                hidden_size=hidden_size,
                batch_first=True,
            )
            self.decoder = nn.Sequential(
                nn.Linear(target_size + hidden_size + 1, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, target_size),
            )

        def forward(self, history, base_future):
            _, encoded = self.encoder(history)
            context = encoded[-1]
            batch_size, frames, _ = base_future.shape
            repeated_context = context.unsqueeze(1).expand(-1, frames, -1)
            time_values = torch.linspace(
                0.0,
                1.0,
                frames,
                device=base_future.device,
                dtype=base_future.dtype,
            )
            time_values = time_values.view(1, frames, 1).expand(batch_size, -1, -1)
            decoder_input = torch.cat([base_future, repeated_context, time_values], dim=-1)
            return self.decoder(decoder_input)

    class TemporalTransformerResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_projection = nn.Linear(history_size + 1, hidden_size)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.context_norm = nn.LayerNorm(hidden_size * 2)
            self.decoder = nn.Sequential(
                nn.Linear(target_size + hidden_size * 2 + 1, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, target_size),
            )

        def forward(self, history, base_future):
            batch_size, history_steps, _ = history.shape
            history_time = torch.linspace(
                0.0,
                1.0,
                history_steps,
                device=history.device,
                dtype=history.dtype,
            )
            history_time = history_time.view(1, history_steps, 1).expand(batch_size, -1, -1)
            history_tokens = self.input_projection(torch.cat([history, history_time], dim=-1))
            encoded = self.encoder(history_tokens)
            context = self.context_norm(torch.cat([encoded[:, -1], encoded.mean(dim=1)], dim=-1))

            future_steps = base_future.shape[1]
            repeated_context = context.unsqueeze(1).expand(-1, future_steps, -1)
            future_time = torch.linspace(
                0.0,
                1.0,
                future_steps,
                device=base_future.device,
                dtype=base_future.dtype,
            )
            future_time = future_time.view(1, future_steps, 1).expand(batch_size, -1, -1)
            decoder_input = torch.cat([base_future, repeated_context, future_time], dim=-1)
            return self.decoder(decoder_input)

    class TemporalConvBlock(nn.Module):
        def __init__(self, dilation: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(
                hidden_size,
                hidden_size,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            self.norm1 = nn.BatchNorm1d(hidden_size)
            self.conv2 = nn.Conv1d(
                hidden_size,
                hidden_size,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            self.norm2 = nn.BatchNorm1d(hidden_size)
            self.dropout = nn.Dropout(dropout)
            self.activation = nn.GELU()

        def forward(self, features):
            residual = features
            output = self.conv1(features)
            output = self.activation(self.norm1(output))
            output = self.dropout(output)
            output = self.conv2(output)
            output = self.activation(self.norm2(output))
            output = self.dropout(output)
            return residual + output

    class TemporalTCNResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_projection = nn.Linear(history_size + 1, hidden_size)
            self.blocks = nn.Sequential(
                *[
                    TemporalConvBlock(dilation=2**layer_idx)
                    for layer_idx in range(max(num_layers, 1))
                ]
            )
            self.context_norm = nn.LayerNorm(hidden_size * 2)
            self.decoder = nn.Sequential(
                nn.Linear(target_size + hidden_size * 2 + 1, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, target_size),
            )

        def forward(self, history, base_future):
            batch_size, history_steps, _ = history.shape
            history_time = torch.linspace(
                0.0,
                1.0,
                history_steps,
                device=history.device,
                dtype=history.dtype,
            )
            history_time = history_time.view(1, history_steps, 1).expand(batch_size, -1, -1)
            history_tokens = self.input_projection(torch.cat([history, history_time], dim=-1))
            encoded = self.blocks(history_tokens.transpose(1, 2)).transpose(1, 2)
            context = self.context_norm(torch.cat([encoded[:, -1], encoded.mean(dim=1)], dim=-1))

            future_steps = base_future.shape[1]
            repeated_context = context.unsqueeze(1).expand(-1, future_steps, -1)
            future_time = torch.linspace(
                0.0,
                1.0,
                future_steps,
                device=base_future.device,
                dtype=base_future.dtype,
            )
            future_time = future_time.view(1, future_steps, 1).expand(batch_size, -1, -1)
            decoder_input = torch.cat([base_future, repeated_context, future_time], dim=-1)
            return self.decoder(decoder_input)

    if model_kind == "gru":
        return TemporalGRUResidualModel()
    if model_kind == "transformer":
        return TemporalTransformerResidualModel()
    if model_kind == "tcn":
        return TemporalTCNResidualModel()
    raise ValueError(f"Unsupported temporal model kind: {model_kind}")


def temporal_field_residual_loss(
    prediction,
    target,
    target_columns: list[str],
    endpoint_weight: float,
    mse_weight: float,
    frame_weights=None,
):
    scale = coordinate_scales(target_columns).astype(np.float32)
    torch, _, _, _ = import_torch()
    scale_tensor = torch.from_numpy(scale).to(prediction.device).reshape(1, 1, -1)
    pair_count = len(target_columns) // 2
    prediction_pairs = prediction.reshape(-1, PREDICT_FRAMES, pair_count, 2)
    target_pairs = target.reshape(-1, PREDICT_FRAMES, pair_count, 2)
    scale_pairs = scale_tensor.reshape(1, 1, pair_count, 2)
    scaled_error = (prediction_pairs - target_pairs) * scale_pairs
    distances = (scaled_error.pow(2).sum(dim=-1) + 1e-12).sqrt()
    if frame_weights is None:
        loss = distances.mean()
    else:
        weights = frame_weights.reshape(1, PREDICT_FRAMES, 1)
        per_sample = (distances * weights).sum(dim=(1, 2))
        loss = (per_sample / weights.sum().clamp_min(1e-12) / pair_count).mean()
    if endpoint_weight > 0:
        loss = loss + endpoint_weight * distances[:, -1].mean()
    if mse_weight > 0:
        loss = loss + mse_weight * (prediction - target).pow(2).mean()
    return loss


def train_temporal_model(
    train_dataset: TemporalDataset,
    validation_dataset: TemporalDataset,
    hidden_size: int,
    dropout: float,
    model_kind: str,
    num_layers: int,
    num_heads: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    endpoint_weight: float,
    mse_weight: float,
    frame_weights: np.ndarray | None,
    patience: int,
    seed: int,
    device_name: str,
):
    torch, nn, DataLoader, TensorDataset = import_torch()
    torch.manual_seed(seed)

    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = make_temporal_model(
        history_size=train_dataset.history.shape[-1],
        target_size=train_dataset.base_future.shape[-1],
        hidden_size=hidden_size,
        dropout=dropout,
        model_kind=model_kind,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    frame_weight_tensor = (
        torch.from_numpy(frame_weights.astype(np.float32)).to(device)
        if frame_weights is not None
        else None
    )

    train_tensors = TensorDataset(
        torch.from_numpy(train_dataset.history),
        torch.from_numpy(train_dataset.base_future),
        torch.from_numpy(train_dataset.residuals),
    )
    loader = DataLoader(train_tensors, batch_size=batch_size, shuffle=True)
    validation_history = torch.from_numpy(validation_dataset.history).to(device)
    validation_base = torch.from_numpy(validation_dataset.base_future).to(device)
    validation_target = torch.from_numpy(validation_dataset.residuals).to(device)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for history, base_future, target in loader:
            history = history.to(device)
            base_future = base_future.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(history, base_future)
            loss = temporal_field_residual_loss(
                prediction,
                target,
                train_dataset.target_columns,
                endpoint_weight,
                mse_weight,
                frame_weight_tensor,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(history)
            total_count += len(history)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            validation_prediction = model(validation_history, validation_base)
            validation_loss = float(
                temporal_field_residual_loss(
                    validation_prediction,
                    validation_target,
                    train_dataset.target_columns,
                    endpoint_weight,
                    mse_weight,
                    frame_weight_tensor,
                ).cpu()
            )

        train_loss = total_loss / max(total_count, 1)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch
        elif patience > 0 and epoch - best_epoch >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, TorchTrainingHistory(
        train_loss=train_losses,
        validation_loss=validation_losses,
        best_epoch=best_epoch,
    ), str(device)


def predict_temporal_residuals(model, dataset: TemporalDataset, device_name: str) -> np.ndarray:
    torch, _, _, _ = import_torch()
    device = torch.device(device_name)
    model.eval()
    with torch.no_grad():
        history = torch.from_numpy(dataset.history).to(device)
        base_future = torch.from_numpy(dataset.base_future).to(device)
        prediction = model(history, base_future).detach().cpu().numpy()
    return prediction.astype(np.float32)


def temporal_residuals_to_frames(
    dataset: TemporalDataset,
    predicted_residuals: np.ndarray,
    alpha: float,
    frames: int = PREDICT_FRAMES,
) -> dict[str, pd.DataFrame]:
    return residuals_to_frames(
        dataset=type(
            "ResidualLikeDataset",
            (),
            {
                "names": dataset.names,
                "base_frames": dataset.base_frames,
                "target_columns": dataset.target_columns,
            },
        )(),
        predicted_residuals=predicted_residuals.reshape(len(dataset.names), -1),
        alpha=alpha,
        target_columns=dataset.target_columns,
        frames=frames,
    )


def evaluate_temporal_predictions(
    dataset: TemporalDataset,
    predicted_residuals: np.ndarray,
    gt_dir: Path,
    alphas: list[float],
    frames: int = PREDICT_FRAMES,
) -> list[tuple[float, EvaluationResult]]:
    gt_frames = read_tracking_frames(gt_dir)
    results = []
    for alpha in alphas:
        prediction_frames = temporal_residuals_to_frames(dataset, predicted_residuals, alpha, frames)
        scores = [
            compute_scene_score(name, prediction_frames[name], gt_frames[name])
            for name in dataset.names
        ]
        results.append((alpha, EvaluationResult(scores=scores)))
    return sorted(
        results,
        key=lambda item: item[1].overall_average_error
        if item[1].overall_average_error is not None
        else float("inf"),
    )


def save_temporal_checkpoint(
    path: Path,
    model,
    history_frames: int,
    hidden_size: int,
    dropout: float,
    model_kind: str,
    num_layers: int,
    num_heads: int,
    alpha: float,
    history_columns: list[str],
    target_columns: list[str],
    device_name: str,
    metadata: dict[str, str],
) -> None:
    torch, _, _, _ = import_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "history_frames": history_frames,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "model_kind": model_kind,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "alpha": alpha,
            "device": device_name,
            "metadata": metadata,
            "history_columns": history_columns,
            "target_columns": target_columns,
        },
        path,
    )


def load_temporal_checkpoint(path: Path, device_name: str):
    torch, _, _, _ = import_torch()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    history_columns = [str(column) for column in checkpoint.get("history_columns", evaluated_columns())]
    target_columns = [str(column) for column in checkpoint.get("target_columns", evaluated_columns())]
    model = make_temporal_model(
        history_size=len(history_columns),
        target_size=len(target_columns),
        hidden_size=int(checkpoint["hidden_size"]),
        dropout=float(checkpoint["dropout"]),
        model_kind=str(checkpoint.get("model_kind", "gru")),
        num_layers=int(checkpoint.get("num_layers", 2)),
        num_heads=int(checkpoint.get("num_heads", 4)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(device)
    return model, checkpoint, str(device)


def build_temporal_report(
    baseline_error: float,
    history: TorchTrainingHistory,
    results: list[tuple[float, EvaluationResult]],
    model_path: Path,
    device_name: str,
) -> str:
    lines = [
        "# PyTorch Temporal Residual Experiment Report",
        "",
        f"- Model path: `{model_path}`",
        f"- Device: `{device_name}`",
        f"- Baseline validation error: `{baseline_error:.4f}`",
        f"- Best validation-loss epoch: `{history.best_epoch}`",
        f"- Final train loss: `{history.train_loss[-1]:.6f}`",
        f"- Final validation loss: `{history.validation_loss[-1]:.6f}`",
        "",
        "| Alpha | Overall Average Error | Endpoint Error |",
        "| ---: | ---: | ---: |",
    ]
    for alpha, evaluation in results:
        endpoint_error = float(np.mean([score.endpoint_error for score in evaluation.scores]))
        lines.append(
            f"| {alpha:.2f} | {evaluation.overall_average_error:.4f} | {endpoint_error:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)
