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


@dataclass(frozen=True)
class TorchTrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


def normalized_history_sequence(input_df: pd.DataFrame, history_frames: int) -> np.ndarray:
    columns = evaluated_columns()
    scales = coordinate_scales(columns)
    history = input_df[columns].tail(history_frames).to_numpy(dtype=np.float32)

    if len(history) < history_frames:
        first_row = history[:1]
        padding = np.repeat(first_row, history_frames - len(history), axis=0)
        history = np.vstack([padding, history])

    return (history / scales).astype(np.float32)


def normalized_future_sequence(df: pd.DataFrame, frames: int = PREDICT_FRAMES) -> np.ndarray:
    columns = evaluated_columns()
    return (df[columns].head(frames).to_numpy(dtype=np.float32) / coordinate_scales(columns)).astype(
        np.float32
    )


def residual_sequence(
    gt_df: pd.DataFrame,
    base_df: pd.DataFrame,
    frames: int = PREDICT_FRAMES,
) -> np.ndarray:
    columns = evaluated_columns()
    scales = coordinate_scales(columns)
    gt_values = gt_df[columns].head(frames).to_numpy(dtype=np.float32)
    base_values = base_df[columns].head(frames).to_numpy(dtype=np.float32)
    return ((gt_values - base_values) / scales).astype(np.float32)


def build_temporal_dataset(
    input_dir: Path,
    base_dir: Path,
    gt_dir: Path | None,
    history_frames: int,
    frames: int = PREDICT_FRAMES,
) -> TemporalDataset:
    input_frames = read_tracking_frames(input_dir)
    base_frames = read_tracking_frames(base_dir)
    gt_frames = read_tracking_frames(gt_dir) if gt_dir is not None else None
    names = sorted(input_frames)

    history = []
    base_future = []
    residuals = []
    for name in names:
        history.append(normalized_history_sequence(input_frames[name], history_frames))
        base_future.append(normalized_future_sequence(base_frames[name], frames))
        if gt_frames is not None:
            residuals.append(residual_sequence(gt_frames[name], base_frames[name], frames))

    residual_array = np.stack(residuals).astype(np.float32) if residuals else None
    return TemporalDataset(
        names=names,
        history=np.stack(history).astype(np.float32),
        base_future=np.stack(base_future).astype(np.float32),
        residuals=residual_array,
        base_frames=base_frames,
    )


def make_temporal_model(input_size: int, hidden_size: int, dropout: float):
    torch, nn, _, _ = import_torch()

    class TemporalResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                batch_first=True,
            )
            self.decoder = nn.Sequential(
                nn.Linear(input_size + hidden_size + 1, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, input_size),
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

    return TemporalResidualModel()


def train_temporal_model(
    train_dataset: TemporalDataset,
    validation_dataset: TemporalDataset,
    hidden_size: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    device_name: str,
):
    torch, nn, DataLoader, TensorDataset = import_torch()
    torch.manual_seed(seed)

    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = make_temporal_model(
        input_size=train_dataset.history.shape[-1],
        hidden_size=hidden_size,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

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
            loss = loss_fn(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(history)
            total_count += len(history)

        model.eval()
        with torch.no_grad():
            validation_prediction = model(validation_history, validation_base)
            validation_loss = float(loss_fn(validation_prediction, validation_target).cpu())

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
                "target_columns": evaluated_columns(),
            },
        )(),
        predicted_residuals=predicted_residuals.reshape(len(dataset.names), -1),
        alpha=alpha,
        target_columns=evaluated_columns(),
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
    alpha: float,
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
            "alpha": alpha,
            "device": device_name,
            "metadata": metadata,
            "columns": evaluated_columns(),
        },
        path,
    )


def load_temporal_checkpoint(path: Path, device_name: str):
    torch, _, _, _ = import_torch()
    checkpoint = torch.load(path, map_location="cpu")
    model = make_temporal_model(
        input_size=len(checkpoint["columns"]),
        hidden_size=int(checkpoint["hidden_size"]),
        dropout=float(checkpoint["dropout"]),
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
