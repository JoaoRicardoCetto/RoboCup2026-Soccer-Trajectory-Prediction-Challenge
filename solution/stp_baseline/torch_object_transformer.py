from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import PREDICT_FRAMES
from .evaluation import EvaluationResult, compute_scene_score, read_tracking_frames
from .neural_residual import coordinate_scales, residuals_to_frames
from .schema import evaluated_columns
from .torch_temporal import PyTorchRequiredError, import_torch


@dataclass(frozen=True)
class ObjectTransformerDataset:
    names: list[str]
    history: np.ndarray
    base_future: np.ndarray
    target_future: np.ndarray | None
    residuals: np.ndarray | None
    base_frames: dict[str, pd.DataFrame]
    object_names: list[str]


@dataclass(frozen=True)
class ObjectTransformerHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


def object_names_from_columns(columns: list[str] | None = None) -> list[str]:
    if columns is None:
        columns = evaluated_columns()
    return [columns[idx][:-2] for idx in range(0, len(columns), 2)]


def object_coordinate_scales(columns: list[str] | None = None) -> np.ndarray:
    if columns is None:
        columns = evaluated_columns()
    return coordinate_scales(columns).reshape(-1, 2).astype(np.float32)


def _normalized_object_positions(df: pd.DataFrame, frames: int, tail: bool) -> np.ndarray:
    columns = evaluated_columns()
    values = (
        df[columns].tail(frames).to_numpy(dtype=np.float32)
        if tail
        else df[columns].head(frames).to_numpy(dtype=np.float32)
    )
    if len(values) < frames:
        pad_row = values[:1] if len(values) else np.zeros((1, len(columns)), dtype=np.float32)
        padding = np.repeat(pad_row, frames - len(values), axis=0)
        values = np.vstack([padding, values]) if tail else np.vstack([values, padding])
    normalized = values / coordinate_scales(columns)
    return normalized.reshape(frames, -1, 2).astype(np.float32)


def _append_velocity(positions: np.ndarray) -> np.ndarray:
    velocity = np.zeros_like(positions)
    velocity[1:] = positions[1:] - positions[:-1]
    return np.concatenate([positions, velocity], axis=-1).astype(np.float32)


def normalized_object_history(input_df: pd.DataFrame, history_frames: int) -> np.ndarray:
    return _append_velocity(_normalized_object_positions(input_df, history_frames, tail=True))


def normalized_object_future(df: pd.DataFrame, frames: int = PREDICT_FRAMES) -> np.ndarray:
    return _append_velocity(_normalized_object_positions(df, frames, tail=False))


def normalized_object_positions(df: pd.DataFrame, frames: int = PREDICT_FRAMES) -> np.ndarray:
    return _normalized_object_positions(df, frames, tail=False)


def build_object_transformer_dataset(
    input_dir: Path,
    base_dir: Path,
    gt_dir: Path | None,
    history_frames: int,
    frames: int = PREDICT_FRAMES,
) -> ObjectTransformerDataset:
    input_frames = read_tracking_frames(input_dir)
    base_frames = read_tracking_frames(base_dir)
    gt_frames = read_tracking_frames(gt_dir) if gt_dir is not None else None
    names = sorted(input_frames)

    history = []
    base_future = []
    target_future = []
    residuals = []
    for name in names:
        base_positions = normalized_object_positions(base_frames[name], frames)
        history.append(normalized_object_history(input_frames[name], history_frames))
        base_future.append(normalized_object_future(base_frames[name], frames))
        if gt_frames is not None:
            target_positions = normalized_object_positions(gt_frames[name], frames)
            target_future.append(target_positions)
            residuals.append(target_positions - base_positions)

    return ObjectTransformerDataset(
        names=names,
        history=np.stack(history).astype(np.float32),
        base_future=np.stack(base_future).astype(np.float32),
        target_future=np.stack(target_future).astype(np.float32) if target_future else None,
        residuals=np.stack(residuals).astype(np.float32) if residuals else None,
        base_frames=base_frames,
        object_names=object_names_from_columns(),
    )


def make_object_transformer_model(
    object_count: int,
    hidden_size: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
    residual_scale: float,
):
    torch, nn, _, _ = import_torch()

    class ObjectTransformerResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.residual_scale = residual_scale
            self.object_embedding = nn.Embedding(object_count, hidden_size)
            self.history_encoder = nn.GRU(
                input_size=4,
                hidden_size=hidden_size,
                batch_first=True,
            )
            object_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.object_encoder = nn.TransformerEncoder(object_layer, num_layers=num_layers)
            self.future_input = nn.Linear(5, hidden_size)
            self.future_decoder = nn.GRU(
                input_size=hidden_size,
                hidden_size=hidden_size,
                batch_first=True,
            )
            self.output = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 2),
            )

        def forward(self, history, base_future):
            batch_size, history_steps, object_count, _ = history.shape
            _, encoded = self.history_encoder(
                history.permute(0, 2, 1, 3).reshape(batch_size * object_count, history_steps, 4)
            )
            object_context = encoded[-1].reshape(batch_size, object_count, self.hidden_size)

            object_ids = torch.arange(object_count, device=history.device)
            object_embed = self.object_embedding(object_ids).unsqueeze(0)
            object_context = self.object_encoder(object_context + object_embed)

            future_steps = base_future.shape[1]
            time_values = torch.linspace(
                0.0,
                1.0,
                future_steps,
                device=base_future.device,
                dtype=base_future.dtype,
            ).view(1, future_steps, 1, 1)
            time_values = time_values.expand(batch_size, future_steps, object_count, 1)
            future_features = torch.cat([base_future, time_values], dim=-1)

            future_tokens = self.future_input(future_features)
            future_tokens = future_tokens + object_context.unsqueeze(1)
            future_tokens = future_tokens + object_embed.unsqueeze(1)
            future_tokens = future_tokens.permute(0, 2, 1, 3).reshape(
                batch_size * object_count,
                future_steps,
                self.hidden_size,
            )
            initial_state = (object_context + object_embed).reshape(
                batch_size * object_count,
                self.hidden_size,
            )
            encoded_future, _ = self.future_decoder(future_tokens, initial_state.unsqueeze(0))
            residuals = self.residual_scale * torch.tanh(self.output(encoded_future))
            return residuals.reshape(batch_size, future_steps, object_count, 2)

    return ObjectTransformerResidualModel()


def field_distance_loss(
    prediction_residuals,
    base_future,
    target_future,
    coordinate_scale,
    object_weights,
    endpoint_weight: float,
    residual_weight: float,
):
    prediction_positions = base_future[..., :2] + prediction_residuals
    scaled_error = (prediction_positions - target_future) * coordinate_scale
    distances = (scaled_error.pow(2).sum(dim=-1) + 1e-12).sqrt()
    weighted_distances = distances * object_weights
    loss = weighted_distances.mean() / object_weights.mean().clamp_min(1e-6)
    if endpoint_weight > 0:
        endpoint_distances = distances[:, -1] * object_weights.squeeze(0).squeeze(0)
        endpoint_loss = endpoint_distances.mean() / object_weights.mean().clamp_min(1e-6)
        loss = loss + endpoint_weight * endpoint_loss
    if residual_weight > 0:
        loss = loss + residual_weight * prediction_residuals.pow(2).mean()
    return loss


def train_object_transformer_model(
    train_dataset: ObjectTransformerDataset,
    validation_dataset: ObjectTransformerDataset,
    hidden_size: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
    residual_scale: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    endpoint_weight: float,
    residual_weight: float,
    ball_loss_weight: float,
    player_loss_weight: float,
    patience: int,
    seed: int,
    device_name: str,
):
    torch, _, DataLoader, TensorDataset = import_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = make_object_transformer_model(
        object_count=train_dataset.history.shape[2],
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
        residual_scale=residual_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    coordinate_scale = torch.from_numpy(object_coordinate_scales()).to(device)
    object_weight_values = np.array(
        [
            ball_loss_weight if name == "b" else player_loss_weight
            for name in train_dataset.object_names
        ],
        dtype=np.float32,
    )
    object_weights = torch.from_numpy(object_weight_values).view(1, 1, -1).to(device)

    train_tensors = TensorDataset(
        torch.from_numpy(train_dataset.history),
        torch.from_numpy(train_dataset.base_future),
        torch.from_numpy(train_dataset.target_future),
    )
    loader = DataLoader(train_tensors, batch_size=batch_size, shuffle=True)
    validation_history = torch.from_numpy(validation_dataset.history).to(device)
    validation_base = torch.from_numpy(validation_dataset.base_future).to(device)
    validation_target = torch.from_numpy(validation_dataset.target_future).to(device)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for history, base_future, target_future in loader:
            history = history.to(device)
            base_future = base_future.to(device)
            target_future = target_future.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(history, base_future)
            loss = field_distance_loss(
                prediction,
                base_future,
                target_future,
                coordinate_scale,
                object_weights,
                endpoint_weight,
                residual_weight,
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
                field_distance_loss(
                    validation_prediction,
                    validation_base,
                    validation_target,
                    coordinate_scale,
                    object_weights,
                    endpoint_weight,
                    residual_weight,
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

    return model, ObjectTransformerHistory(
        train_loss=train_losses,
        validation_loss=validation_losses,
        best_epoch=best_epoch,
    ), str(device)


def predict_object_transformer_residuals(
    model,
    dataset: ObjectTransformerDataset,
    device_name: str,
    batch_size: int = 64,
) -> np.ndarray:
    torch, _, DataLoader, TensorDataset = import_torch()
    device = torch.device(device_name)
    model.eval()
    tensors = TensorDataset(
        torch.from_numpy(dataset.history),
        torch.from_numpy(dataset.base_future),
    )
    loader = DataLoader(tensors, batch_size=batch_size, shuffle=False)
    predictions = []
    with torch.no_grad():
        for history, base_future in loader:
            prediction = model(history.to(device), base_future.to(device))
            predictions.append(prediction.detach().cpu().numpy())
    return np.concatenate(predictions, axis=0).astype(np.float32)


def object_residuals_to_flat(predicted_residuals: np.ndarray) -> np.ndarray:
    return predicted_residuals.reshape(predicted_residuals.shape[0], -1).astype(np.float32)


def object_transformer_residuals_to_frames(
    dataset: ObjectTransformerDataset,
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
        predicted_residuals=object_residuals_to_flat(predicted_residuals),
        alpha=alpha,
        target_columns=evaluated_columns(),
        frames=frames,
    )


def evaluate_object_transformer_predictions(
    dataset: ObjectTransformerDataset,
    predicted_residuals: np.ndarray,
    gt_dir: Path,
    alphas: list[float],
    frames: int = PREDICT_FRAMES,
) -> list[tuple[float, EvaluationResult]]:
    gt_frames = read_tracking_frames(gt_dir)
    results = []
    for alpha in alphas:
        prediction_frames = object_transformer_residuals_to_frames(
            dataset,
            predicted_residuals,
            alpha,
            frames,
        )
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


def save_object_transformer_checkpoint(
    path: Path,
    model,
    history_frames: int,
    hidden_size: int,
    num_heads: int,
    num_layers: int,
    dropout: float,
    residual_scale: float,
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
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dropout": dropout,
            "residual_scale": residual_scale,
            "alpha": alpha,
            "device": device_name,
            "metadata": metadata,
            "columns": evaluated_columns(),
            "object_names": object_names_from_columns(),
        },
        path,
    )


def load_object_transformer_checkpoint(path: Path, device_name: str):
    torch, _, _, _ = import_torch()
    checkpoint = torch.load(path, map_location="cpu")
    model = make_object_transformer_model(
        object_count=len(checkpoint["object_names"]),
        hidden_size=int(checkpoint["hidden_size"]),
        num_heads=int(checkpoint["num_heads"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
        residual_scale=float(checkpoint.get("residual_scale", 0.15)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(device)
    return model, checkpoint, str(device)


def build_object_transformer_report(
    baseline_error: float,
    history: ObjectTransformerHistory,
    results: list[tuple[float, EvaluationResult]],
    model_path: Path,
    device_name: str,
) -> str:
    lines = [
        "# PyTorch Object Transformer Residual Experiment Report",
        "",
        f"- Model path: `{model_path}`",
        f"- Device: `{device_name}`",
        f"- Baseline validation error: `{baseline_error:.4f}`",
        f"- Best validation-loss epoch: `{history.best_epoch}`",
        f"- Final train field loss: `{history.train_loss[-1]:.6f}`",
        f"- Final validation field loss: `{history.validation_loss[-1]:.6f}`",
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
