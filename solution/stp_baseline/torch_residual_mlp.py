from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .constants import PREDICT_FRAMES
from .evaluation import EvaluationResult
from .neural_residual import (
    NeuralEvaluation,
    ResidualDataset,
    build_neural_report,
    evaluate_neural_predictions,
    future_scales,
)
from .torch_temporal import PyTorchRequiredError, import_torch


@dataclass(frozen=True)
class TorchResidualMLPHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


def make_torch_residual_mlp(
    input_size: int,
    output_size: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    residual_scale: float,
):
    torch, nn, _, _ = import_torch()

    class TorchResidualMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers = []
            current_size = input_size
            for _ in range(num_layers):
                layers.extend(
                    [
                        nn.Linear(current_size, hidden_size),
                        nn.LayerNorm(hidden_size),
                        nn.GELU(),
                        nn.Dropout(dropout),
                    ]
                )
                current_size = hidden_size
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(current_size, output_size)
            self.residual_scale = residual_scale

        def forward(self, features):
            output = self.head(self.body(features))
            if self.residual_scale > 0:
                return self.residual_scale * torch.tanh(output)
            return output

    return TorchResidualMLP()


def fit_standardizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0).astype(np.float32)
    std = features.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def normalize_features(features, mean, std):
    return (features - mean) / std


def field_residual_loss(
    prediction,
    target,
    scale,
    endpoint_weight: float,
    mse_weight: float,
    frame_weights=None,
):
    pair_count = target.shape[1] // (PREDICT_FRAMES * 2)
    prediction_pairs = prediction.reshape(-1, PREDICT_FRAMES, pair_count, 2)
    target_pairs = target.reshape(-1, PREDICT_FRAMES, pair_count, 2)
    scale_pairs = scale.reshape(1, PREDICT_FRAMES, pair_count, 2)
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


def train_torch_residual_mlp(
    train_dataset: ResidualDataset,
    validation_dataset: ResidualDataset,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    residual_scale: float,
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
    progress_callback: Callable[[dict], None] | None = None,
):
    torch, _, DataLoader, TensorDataset = import_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    input_mean, input_std = fit_standardizer(train_dataset.features)
    x_train = normalize_features(train_dataset.features, input_mean, input_std).astype(np.float32)
    x_validation = normalize_features(validation_dataset.features, input_mean, input_std).astype(
        np.float32
    )

    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = make_torch_residual_mlp(
        input_size=x_train.shape[1],
        output_size=train_dataset.residuals.shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        residual_scale=residual_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scale = torch.from_numpy(future_scales(PREDICT_FRAMES, train_dataset.target_columns)).to(device)
    frame_weight_tensor = (
        torch.from_numpy(frame_weights.astype(np.float32)).to(device)
        if frame_weights is not None
        else None
    )

    train_tensors = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(train_dataset.residuals),
    )
    loader = DataLoader(train_tensors, batch_size=batch_size, shuffle=True)
    validation_features = torch.from_numpy(x_validation).to(device)
    validation_targets = torch.from_numpy(validation_dataset.residuals).to(device)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for features, target in loader:
            features = features.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = field_residual_loss(
                prediction,
                target,
                scale,
                endpoint_weight,
                mse_weight,
                frame_weight_tensor,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(features)
            total_count += len(features)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            validation_prediction = model(validation_features)
            validation_loss = float(
                field_residual_loss(
                    validation_prediction,
                    validation_targets,
                    scale,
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
        if progress_callback is not None:
            progress_callback({
                "epoch": epoch, "train_loss": train_loss,
                "validation_loss": validation_loss, "best_epoch": best_epoch,
                "device": str(device),
            })
        if patience > 0 and epoch - best_epoch >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, TorchResidualMLPHistory(train_losses, validation_losses, best_epoch), {
        "device": str(device),
        "input_mean": input_mean,
        "input_std": input_std,
    }


def predict_torch_residual_mlp(
    model,
    features: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    device_name: str,
    batch_size: int = 256,
) -> np.ndarray:
    torch, _, DataLoader, TensorDataset = import_torch()
    device = torch.device(device_name)
    normalized = normalize_features(features, input_mean, input_std).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(normalized)), batch_size=batch_size)
    predictions = []
    model.eval()
    with torch.no_grad():
        for (batch_features,) in loader:
            prediction = model(batch_features.to(device))
            predictions.append(prediction.detach().cpu().numpy())
    return np.vstack(predictions).astype(np.float32)


def save_torch_residual_mlp_checkpoint(
    path: Path,
    model,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    history_frames: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    residual_scale: float,
    alpha: float,
    target_columns: list[str],
    metadata: dict[str, str],
) -> None:
    torch, _, _, _ = import_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_mean": input_mean,
            "input_std": input_std,
            "history_frames": history_frames,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "residual_scale": residual_scale,
            "alpha": alpha,
            "target_columns": target_columns,
            "metadata": metadata,
        },
        path,
    )


def load_torch_residual_mlp_checkpoint(path: Path, device_name: str):
    torch, _, _, _ = import_torch()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = make_torch_residual_mlp(
        input_size=len(checkpoint["input_mean"]),
        output_size=len(checkpoint["target_columns"]) * PREDICT_FRAMES,
        hidden_size=int(checkpoint["hidden_size"]),
        num_layers=int(checkpoint["num_layers"]),
        dropout=float(checkpoint["dropout"]),
        residual_scale=float(checkpoint["residual_scale"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(device)
    return model, checkpoint, str(device)


def build_torch_residual_report(
    baseline_error: float,
    history: TorchResidualMLPHistory,
    evaluations: list[NeuralEvaluation],
    model_path: Path,
    device_name: str,
) -> str:
    return build_neural_report(
        baseline_error=baseline_error,
        history=type(
            "HistoryLike",
            (),
            {
                "train_loss": history.train_loss,
                "validation_loss": history.validation_loss,
                "best_epoch": history.best_epoch,
            },
        )(),
        evaluations=evaluations,
        model_path=model_path,
    ).replace(
        "# Neural Residual Experiment Report",
        "# PyTorch Deep Residual MLP Experiment Report",
        1,
    ).replace(
        f"- Model path: `{model_path}`",
        f"- Model path: `{model_path}`\n- Device: `{device_name}`",
        1,
    )
