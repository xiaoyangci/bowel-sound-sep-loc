from __future__ import annotations

from functools import lru_cache
from itertools import permutations

import torch


@lru_cache(maxsize=16)
def _source_permutations(n_sources: int) -> tuple[tuple[int, ...], ...]:
    return tuple(permutations(range(n_sources)))


def _permutation_tensor(n_sources: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(_source_permutations(n_sources), dtype=torch.long, device=device)


def pairwise_source_losses(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    pred_sources = outputs["sources"]
    true_sources = batch["sources"]
    pred_coords = outputs["coords_norm"]
    true_coords = batch["coords_norm"]
    sep_pair = (pred_sources.unsqueeze(2) - true_sources.unsqueeze(1)).pow(2).mean(dim=(3, 4)).transpose(1, 2)
    coord_pair = (pred_coords.unsqueeze(2) - true_coords.unsqueeze(1)).pow(2).mean(dim=3).transpose(1, 2)
    dry_pair = None
    if "dry_sources" in outputs and "dry_sources" in batch:
        dry_pair = (outputs["dry_sources"].unsqueeze(2) - batch["dry_sources"].unsqueeze(1)).pow(2).mean(dim=3).transpose(1, 2)
    return sep_pair, coord_pair, dry_pair


def best_source_permutation(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    separation_weight: float,
    coord_weight: float,
    dry_weight: float = 0.0,
    coord_source_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    sep_pair, coord_pair, dry_pair = pairwise_source_losses(outputs, batch)
    n_sources = sep_pair.shape[1]
    perms = _permutation_tensor(n_sources, sep_pair.device)
    target_idx = torch.arange(n_sources, device=sep_pair.device)
    if coord_source_weight is not None:
        coord_source_weight = coord_source_weight.to(device=coord_pair.device, dtype=coord_pair.dtype)
        coord_source_weight = coord_source_weight / torch.clamp(coord_source_weight.mean(dim=1, keepdim=True), min=1.0e-12)

    sep_by_perm = []
    coord_by_perm = []
    dry_by_perm = []
    for perm in perms:
        sep_by_perm.append(sep_pair[:, target_idx, perm].mean(dim=1))
        coord_selected = coord_pair[:, target_idx, perm]
        if coord_source_weight is not None:
            coord_selected = coord_selected * coord_source_weight
        coord_by_perm.append(coord_selected.mean(dim=1))
        if dry_pair is not None:
            dry_by_perm.append(dry_pair[:, target_idx, perm].mean(dim=1))
    sep_by_perm_t = torch.stack(sep_by_perm, dim=1)
    coord_by_perm_t = torch.stack(coord_by_perm, dim=1)
    dry_by_perm_t = torch.stack(dry_by_perm, dim=1) if dry_by_perm else None
    total_by_perm = separation_weight * sep_by_perm_t + coord_weight * coord_by_perm_t
    if dry_by_perm_t is not None:
        total_by_perm = total_by_perm + dry_weight * dry_by_perm_t
    best_idx = torch.argmin(total_by_perm, dim=1)
    best_perm = perms[best_idx]
    batch_idx = torch.arange(sep_pair.shape[0], device=sep_pair.device)
    dry_best = dry_by_perm_t[batch_idx, best_idx] if dry_by_perm_t is not None else None
    return best_perm, sep_by_perm_t[batch_idx, best_idx], coord_by_perm_t[batch_idx, best_idx], dry_best


def align_outputs_to_targets(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    separation_weight: float,
    coord_weight: float,
    dry_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    best_perm, _, _, _ = best_source_permutation(outputs, batch, separation_weight, coord_weight, dry_weight)
    batch_idx = torch.arange(best_perm.shape[0], device=best_perm.device).unsqueeze(1)
    pred_sources = outputs["sources"][batch_idx, best_perm]
    pred_dry_sources = outputs["dry_sources"][batch_idx, best_perm] if "dry_sources" in outputs else None
    pred_coords_norm = outputs["coords_norm"][batch_idx, best_perm]
    return pred_sources, pred_dry_sources, pred_coords_norm, best_perm


def separation_localization_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    separation_weight: float,
    coord_weight: float,
    dry_weight: float = 0.0,
    coord_source_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    _, sep_per_sample, coord_per_sample, dry_per_sample = best_source_permutation(
        outputs,
        batch,
        separation_weight,
        coord_weight,
        dry_weight,
        coord_source_weight=coord_source_weight,
    )
    sep_loss = sep_per_sample.mean()
    coord_loss = coord_per_sample.mean()
    dry_loss = dry_per_sample.mean() if dry_per_sample is not None else torch.zeros((), dtype=sep_loss.dtype, device=sep_loss.device)
    loss = separation_weight * sep_loss + coord_weight * coord_loss + dry_weight * dry_loss
    metrics = {
        "separation": float(sep_loss.detach().cpu()),
        "coord": float(coord_loss.detach().cpu()),
        "dry": float(dry_loss.detach().cpu()),
        "pit": 1.0,
    }
    return loss, metrics


def gaussian_score(distance_mm: torch.Tensor, sigma_mm: float) -> torch.Tensor:
    return torch.exp(-0.5 * distance_mm.pow(2) / max(float(sigma_mm) ** 2, 1.0e-12))


def si_sdr_db(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    scale = (pred * target).sum(dim=-1, keepdim=True) / torch.clamp(target.pow(2).sum(dim=-1, keepdim=True), min=1.0e-12)
    target_proj = scale * target
    noise = pred - target_proj
    ratio = target_proj.pow(2).sum(dim=-1) / torch.clamp(noise.pow(2).sum(dim=-1), min=1.0e-12)
    return 10.0 * torch.log10(torch.clamp(ratio, min=1.0e-12))
