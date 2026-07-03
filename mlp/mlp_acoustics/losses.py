from __future__ import annotations

import torch

from .config import AcousticConfig
from .data import FeatureNormalizer, Normalizer
from .physics import effective_wavenumber, layered_path_features


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (value * weight).sum() / torch.clamp(weight.sum(), min=1.0)


def wrapped_phase_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    phase_pred = torch.atan2(pred[:, 1], pred[:, 0])
    phase_true = torch.atan2(target[:, 1], target[:, 0])
    return torch.atan2(torch.sin(phase_pred - phase_true), torch.cos(phase_pred - phase_true))


def acoustic_loss(
    pred_norm: torch.Tensor,
    batch: dict[str, torch.Tensor],
    normalizer: Normalizer,
    cfg: AcousticConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    target_norm = batch["target"]
    target = batch["target_physical"]
    weight = batch["weight"]
    pred = normalizer.decode_y(pred_norm)

    complex_error = (pred_norm - target_norm).pow(2).sum(dim=1)
    if cfg.amplitude_balance_alpha > 0:
        amp = torch.linalg.norm(target, dim=1).clamp_min(cfg.amplitude_balance_eps)
        amp_scale = amp.pow(cfg.amplitude_balance_alpha)
        ref = amp.detach().median().clamp_min(cfg.amplitude_balance_eps).pow(cfg.amplitude_balance_alpha)
        complex_error = complex_error * (ref / amp_scale).detach()
    complex_mse = _weighted_mean(complex_error, weight)
    log_abs_pred = torch.log(torch.linalg.norm(pred, dim=1) + 1.0e-12)
    log_abs_true = torch.log(torch.linalg.norm(target, dim=1) + 1.0e-12)
    log_abs = _weighted_mean((log_abs_pred - log_abs_true).pow(2), weight)
    phase = _weighted_mean(wrapped_phase_error(pred, target).pow(2), weight)
    loss = cfg.complex_weight * complex_mse + cfg.log_abs_weight * log_abs + cfg.phase_weight * phase
    metrics = {
        "complex": float(complex_mse.detach().cpu()),
        "log_abs": float(log_abs.detach().cpu()),
        "phase": float(phase.detach().cpu()),
    }
    return loss, metrics


def helmholtz_residual_loss(
    model,
    raw: torch.Tensor,
    normalizer: Normalizer,
    cfg: AcousticConfig,
    feature_normalizer: FeatureNormalizer | None = None,
    max_points: int = 2048,
) -> torch.Tensor:
    if cfg.helmholtz_weight <= 0:
        return raw.new_tensor(0.0)
    if raw.shape[0] > max_points:
        idx = torch.randperm(raw.shape[0], device=raw.device)[:max_points]
        raw = raw[idx]
    raw = raw.detach().clone().requires_grad_(True)
    features = layered_path_features(raw, cfg)
    if feature_normalizer is not None:
        features = feature_normalizer.encode_x(features)
    pred = normalizer.decode_y(model(features))
    k = effective_wavenumber(raw, cfg)
    residuals = []
    for comp in [pred[:, 0], pred[:, 1]]:
        lap = 0.0
        for col in [0, 1, 2]:
            grad = torch.autograd.grad(comp.sum(), raw, create_graph=True, retain_graph=True)[0][:, col]
            grad2 = torch.autograd.grad(grad.sum(), raw, create_graph=True, retain_graph=True)[0][:, col]
            lap = lap + grad2 * 1.0e6
        residuals.append(lap + k.pow(2) * comp)
    residual = torch.stack(residuals, dim=1)
    scale = torch.linalg.norm(pred.detach(), dim=1).median().clamp_min(1.0e-9)
    return (residual / scale).pow(2).mean()
