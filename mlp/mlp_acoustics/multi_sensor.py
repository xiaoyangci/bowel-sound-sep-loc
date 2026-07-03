from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .config import AcousticConfig
from .data import iter_clean_csv_rows, source_id_from_path
from .model import FourierFeatures, ResidualBlock


MULTI_FEATURE_GROUPS = {
    "source_raw": "source coordinates plus frequency",
    "source_geom": "source coordinates, frequency, and fixed target9 geometry",
}


@dataclass
class MultiOutputNormalizer:
    y_mean: list[float]
    y_std: list[float]

    def encode_y(self, y: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.y_mean, dtype=y.dtype, device=y.device).view(1, 9, 2)
        std = torch.tensor(self.y_std, dtype=y.dtype, device=y.device).view(1, 9, 2)
        return (y - mean) / std

    def decode_y(self, y: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.y_mean, dtype=y.dtype, device=y.device).view(1, 9, 2)
        std = torch.tensor(self.y_std, dtype=y.dtype, device=y.device).view(1, 9, 2)
        return y * std + mean

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")


@dataclass
class MultiFeatureNormalizer:
    enabled: bool = False
    x_mean: list[float] | None = None
    x_std: list[float] | None = None

    def encode_x(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if self.x_mean is None or self.x_std is None:
            raise ValueError("Feature normalizer is enabled but x_mean/x_std is missing")
        mean = torch.tensor(self.x_mean, dtype=x.dtype, device=x.device)
        std = torch.tensor(self.x_std, dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")


def _feature_from_rows(rows: list[dict[str, str]], feature_group: str) -> np.ndarray:
    first = rows[0]
    xs = float(first["xs_mm"])
    ys = float(first["ys_mm"])
    zs = float(first["zs_mm"])
    freq = float(first["freq_hz"])
    base = [
        xs / 144.0,
        ys / 104.0,
        zs / 105.0,
        freq / 1200.0,
    ]
    if feature_group == "source_raw":
        return np.asarray(base, dtype=np.float32)
    if feature_group != "source_geom":
        choices = ", ".join(sorted(MULTI_FEATURE_GROUPS))
        raise ValueError(f"Unknown multi feature group {feature_group!r}. Choices: {choices}")

    geom: list[float] = []
    for row in sorted(rows, key=lambda item: int(item["point_index"])):
        x = float(row["x_mm"])
        y = float(row["y_mm"])
        z = float(row["z_mm"])
        dx = x - xs
        dy = y - ys
        dz = z - zs
        dist = math.sqrt(dx * dx + dy * dy + dz * dz + 1.0e-9)
        geom.extend([
            dx / 288.0,
            dy / 208.0,
            dz / 210.0,
            dist / 250.0,
        ])
    return np.asarray(base + geom, dtype=np.float32)


def _sensor_coords_from_rows(rows: list[dict[str, str]]) -> np.ndarray:
    coords: list[list[float]] = []
    for row in rows:
        coords.append([
            float(row["x_mm"]) / 144.0,
            float(row["y_mm"]) / 104.0,
            float(row["z_mm"]) / 105.0,
        ])
    return np.asarray(coords, dtype=np.float32)


def _load_target9_examples(path: Path, feature_group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_freq: dict[float, list[dict[str, str]]] = {}
    for row in iter_clean_csv_rows(path):
        point = int(row["point_index"])
        if point > 9:
            continue
        by_freq.setdefault(float(row["freq_hz"]), []).append(row)

    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    sensor_coords: list[np.ndarray] = []
    for freq in sorted(by_freq):
        rows = sorted(by_freq[freq], key=lambda item: int(item["point_index"]))
        points = [int(row["point_index"]) for row in rows]
        if points != list(range(1, 10)):
            raise ValueError(f"{path} frequency={freq} does not contain complete target9 rows: {points}")
        features.append(_feature_from_rows(rows, feature_group))
        targets.append(np.asarray([[float(row["real"]), float(row["imag"])] for row in rows], dtype=np.float32))
        sensor_coords.append(_sensor_coords_from_rows(rows))
    if not features:
        raise ValueError(f"No target9 examples found in {path}")
    return np.stack(features, axis=0), np.stack(targets, axis=0), np.stack(sensor_coords, axis=0)


def fit_multi_output_normalizer(files: list[Path], feature_group: str) -> MultiOutputNormalizer:
    count = 0
    sum_y = np.zeros((9, 2), dtype=np.float64)
    sum_y2 = np.zeros((9, 2), dtype=np.float64)
    for path in files:
        _, y, _ = _load_target9_examples(path, feature_group)
        count += y.shape[0]
        sum_y += y.sum(axis=0)
        sum_y2 += (y * y).sum(axis=0)
    if count == 0:
        raise ValueError("Cannot fit target9 normalizer on an empty training split")
    mean = sum_y / count
    var = np.maximum(sum_y2 / count - mean * mean, 1.0e-24)
    return MultiOutputNormalizer(y_mean=mean.reshape(-1).tolist(), y_std=np.sqrt(var).reshape(-1).tolist())


def fit_multi_feature_normalizer(files: list[Path], feature_group: str, enabled: bool) -> MultiFeatureNormalizer:
    if not enabled:
        return MultiFeatureNormalizer(enabled=False)
    count = 0
    sum_x: np.ndarray | None = None
    sum_x2: np.ndarray | None = None
    for path in files:
        x, _, _ = _load_target9_examples(path, feature_group)
        arr = x.astype(np.float64)
        if sum_x is None:
            sum_x = np.zeros(arr.shape[1], dtype=np.float64)
            sum_x2 = np.zeros(arr.shape[1], dtype=np.float64)
        count += arr.shape[0]
        sum_x += arr.sum(axis=0)
        sum_x2 += (arr * arr).sum(axis=0)
    if count == 0 or sum_x is None or sum_x2 is None:
        raise ValueError("Cannot fit feature normalizer on an empty training split")
    mean = sum_x / count
    var = np.maximum(sum_x2 / count - mean * mean, 1.0e-12)
    return MultiFeatureNormalizer(enabled=True, x_mean=mean.tolist(), x_std=np.sqrt(var).tolist())


class MultiSensorDataset(Dataset):
    def __init__(
        self,
        files: list[Path],
        feature_group: str,
        normalizer: MultiOutputNormalizer,
        feature_normalizer: MultiFeatureNormalizer | None = None,
    ):
        self.files = files
        self.feature_group = feature_group
        self.normalizer = normalizer
        self.feature_normalizer = feature_normalizer or MultiFeatureNormalizer(enabled=False)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.files[index]
        x_arr, y_arr, coord_arr = _load_target9_examples(path, self.feature_group)
        x = torch.tensor(x_arr, dtype=torch.float32)
        y = torch.tensor(y_arr, dtype=torch.float32)
        sensor_coords = torch.tensor(coord_arr, dtype=torch.float32)
        return {
            "features": self.feature_normalizer.encode_x(x),
            "sensor_coords": sensor_coords,
            "target": self.normalizer.encode_y(y),
            "target_physical": y,
            "source_id": torch.full((x.shape[0],), source_id_from_path(path), dtype=torch.long),
        }


def collate_multi_sensor_batches(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.cat([item[key] for item in items], dim=0) for key in items[0]}


class MultiSensorAcousticNet(nn.Module):
    """Predict all target9 complex responses for one source-frequency condition."""

    def __init__(self, cfg: AcousticConfig, feature_dim: int):
        super().__init__()
        self.encoder = FourierFeatures(feature_dim, cfg.fourier_bands)
        self.input = nn.Linear(self.encoder.out_dim, cfg.hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.depth)])
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 18),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.input(self.encoder(features))
        x = self.blocks(x)
        return self.head(x).view(-1, 9, 2)


class SourceSensorDecoderNet(nn.Module):
    """Encode source-frequency once, then decode each target sensor with a sensor token."""

    def __init__(self, cfg: AcousticConfig, feature_dim: int, n_sensors: int = 9):
        super().__init__()
        self.n_sensors = n_sensors
        self.encoder = FourierFeatures(feature_dim, cfg.fourier_bands)
        self.input = nn.Linear(self.encoder.out_dim, cfg.hidden_dim)
        self.source_blocks = nn.Sequential(
            *[ResidualBlock(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.depth)]
        )
        self.sensor_embedding = nn.Parameter(torch.randn(n_sensors, cfg.hidden_dim) * 0.02)
        self.decoder = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim * 2),
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim // 2, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        source = self.input(self.encoder(features))
        source = self.source_blocks(source)
        batch = source.shape[0]
        source_tokens = source[:, None, :].expand(batch, self.n_sensors, source.shape[-1])
        sensor_tokens = self.sensor_embedding[None, :, :].expand(batch, self.n_sensors, -1)
        tokens = torch.cat([source_tokens, sensor_tokens], dim=-1)
        return self.decoder(tokens.reshape(batch * self.n_sensors, -1)).view(batch, self.n_sensors, 2)


class SourceSensorCoordinateDecoderNet(nn.Module):
    """Encode source-frequency once, then decode each sensor from its physical coordinate."""

    def __init__(self, cfg: AcousticConfig, feature_dim: int, n_sensors: int = 9):
        super().__init__()
        self.n_sensors = n_sensors
        self.source_encoder = FourierFeatures(feature_dim, cfg.fourier_bands)
        self.sensor_encoder = FourierFeatures(3, cfg.fourier_bands)
        self.source_input = nn.Linear(self.source_encoder.out_dim, cfg.hidden_dim)
        self.source_blocks = nn.Sequential(
            *[ResidualBlock(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.depth)]
        )
        self.sensor_net = nn.Sequential(
            nn.Linear(self.sensor_encoder.out_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim * 2),
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor, sensor_coords: torch.Tensor) -> torch.Tensor:
        source = self.source_input(self.source_encoder(features))
        source = self.source_blocks(source)
        batch = source.shape[0]
        source_tokens = source[:, None, :].expand(batch, self.n_sensors, source.shape[-1])
        sensor_tokens = self.sensor_net(self.sensor_encoder(sensor_coords.reshape(batch * self.n_sensors, 3)))
        sensor_tokens = sensor_tokens.view(batch, self.n_sensors, -1)
        tokens = torch.cat([source_tokens, sensor_tokens], dim=-1)
        return self.decoder(tokens.reshape(batch * self.n_sensors, -1)).view(batch, self.n_sensors, 2)


def multi_acoustic_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    normalizer: MultiOutputNormalizer,
    cfg: AcousticConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    weight = torch.ones_like(pred[..., 0])
    complex_loss = ((pred - target).pow(2).sum(dim=-1) * weight).sum() / weight.sum().clamp_min(1.0)

    pred_phys = normalizer.decode_y(pred)
    target_phys = normalizer.decode_y(target)
    pred_abs = torch.linalg.norm(pred_phys, dim=-1)
    target_abs = torch.linalg.norm(target_phys, dim=-1)
    log_abs_loss = ((torch.log(pred_abs + 1.0e-12) - torch.log(target_abs + 1.0e-12)).pow(2) * weight).sum() / weight.sum().clamp_min(1.0)

    pred_phase = torch.atan2(pred_phys[..., 1], pred_phys[..., 0])
    target_phase = torch.atan2(target_phys[..., 1], target_phys[..., 0])
    phase_err = torch.atan2(torch.sin(pred_phase - target_phase), torch.cos(pred_phase - target_phase))
    phase_loss = (phase_err.pow(2) * weight).sum() / weight.sum().clamp_min(1.0)

    total = (
        cfg.complex_weight * complex_loss
        + cfg.log_abs_weight * log_abs_loss
        + cfg.phase_weight * phase_loss
    )
    return total, {
        "complex": float(complex_loss.detach().cpu()),
        "log_abs": float(log_abs_loss.detach().cpu()),
        "phase": float(phase_loss.detach().cpu()),
    }


def update_multi_stats(stats: dict[str, float], pred: torch.Tensor, target: torch.Tensor) -> None:
    diff = pred - target
    pred_abs = torch.linalg.norm(pred, dim=-1)
    true_abs = torch.linalg.norm(target, dim=-1)
    pred_phase = torch.atan2(pred[..., 1], pred[..., 0])
    true_phase = torch.atan2(target[..., 1], target[..., 0])
    phase_err = torch.atan2(torch.sin(pred_phase - true_phase), torch.cos(pred_phase - true_phase))
    n = int(target.shape[0] * target.shape[1])
    stats["n_rows"] += n
    stats["complex_se_sum"] += float(diff.pow(2).sum(dim=-1).sum().cpu())
    stats["complex_ae_sum"] += float(torch.linalg.norm(diff, dim=-1).sum().cpu())
    stats["complex_true_norm_sum"] += float(true_abs.sum().cpu())
    stats["abs_ae_sum"] += float((pred_abs - true_abs).abs().sum().cpu())
    stats["abs_true_sum"] += float(true_abs.sum().cpu())
    stats["log_abs_se_sum"] += float((torch.log(pred_abs + 1.0e-12) - torch.log(true_abs + 1.0e-12)).pow(2).sum().cpu())
    stats["phase_abs_sum"] += float(phase_err.abs().sum().cpu())
    stats["phase_se_sum"] += float(phase_err.pow(2).sum().cpu())


def empty_multi_stats() -> dict[str, float]:
    return {
        "n_rows": 0,
        "complex_se_sum": 0.0,
        "complex_ae_sum": 0.0,
        "complex_true_norm_sum": 0.0,
        "abs_ae_sum": 0.0,
        "abs_true_sum": 0.0,
        "log_abs_se_sum": 0.0,
        "phase_abs_sum": 0.0,
        "phase_se_sum": 0.0,
    }


def finalize_multi_stats(stats: dict[str, float]) -> dict[str, float]:
    n = max(int(stats["n_rows"]), 1)
    true_norm = max(stats["complex_true_norm_sum"], 1.0e-12)
    abs_true = max(stats["abs_true_sum"], 1.0e-12)
    return {
        "n_rows": int(stats["n_rows"]),
        "complex_rmse": (stats["complex_se_sum"] / n) ** 0.5,
        "complex_mae": stats["complex_ae_sum"] / n,
        "complex_relative_error": stats["complex_ae_sum"] / true_norm,
        "abs_mae": stats["abs_ae_sum"] / n,
        "abs_relative_error": stats["abs_ae_sum"] / abs_true,
        "log_abs_rmse": (stats["log_abs_se_sum"] / n) ** 0.5,
        "phase_mae_rad": stats["phase_abs_sum"] / n,
        "phase_rmse_rad": (stats["phase_se_sum"] / n) ** 0.5,
    }
