from __future__ import annotations

import torch

from .config import AcousticConfig


def _ellipse_radius(x_mm: torch.Tensor, y_mm: torch.Tensor, a_mm: float, b_mm: float) -> torch.Tensor:
    return torch.sqrt((x_mm / a_mm).pow(2) + (y_mm / b_mm).pow(2) + 1.0e-12)


def point_material_id(x_mm: torch.Tensor, y_mm: torch.Tensor, cfg: AcousticConfig) -> torch.Tensor:
    r0 = _ellipse_radius(x_mm, y_mm, cfg.a0_mm, cfg.b0_mm)
    r1 = _ellipse_radius(x_mm, y_mm, cfg.a1_mm, cfg.b1_mm)
    r2 = _ellipse_radius(x_mm, y_mm, cfg.a2_mm, cfg.b2_mm)
    r3 = _ellipse_radius(x_mm, y_mm, cfg.a3_mm, cfg.b3_mm)
    mat = torch.zeros_like(x_mm, dtype=torch.long)
    mat = torch.where(r3 <= 1.0, torch.ones_like(mat), mat)      # skin
    mat = torch.where(r2 <= 1.0, torch.full_like(mat, 2), mat)   # fat
    mat = torch.where(r1 <= 1.0, torch.full_like(mat, 3), mat)   # muscle
    mat = torch.where(r0 <= 1.0, torch.full_like(mat, 4), mat)   # cavity
    return mat


def material_tables(cfg: AcousticConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    order = ["air", "skin", "fat", "muscle", "cavity"]
    c = torch.tensor([cfg.materials[k].c_mps for k in order], device=device, dtype=torch.float32)
    rho = torch.tensor([cfg.materials[k].rho_kgm3 for k in order], device=device, dtype=torch.float32)
    return c, rho, c * rho


FEATURE_COLUMNS: tuple[str, ...] = (
    "receiver_x",
    "receiver_y",
    "receiver_z",
    "source_x",
    "source_y",
    "source_z",
    "delta_x",
    "delta_y",
    "delta_z",
    "distance",
    "frequency",
    "phase_sin",
    "phase_cos",
    "phase_scaled",
    "effective_sound_speed",
    "effective_density",
    "effective_log_impedance",
    "attenuation_proxy",
    "source_material",
    "receiver_material",
    "air_fraction",
    "skin_fraction",
    "fat_fraction",
    "muscle_fraction",
    "cavity_fraction",
)


FEATURE_GROUPS: dict[str, list[int]] = {
    "f0": [0, 1, 2, 3, 4, 5, 10],
    "f0_raw": [0, 1, 2, 3, 4, 5, 10],
    "f1": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9],
    "f1_geom": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9],
    "raw_plus_geom": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9],
    "f1_only": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9],
    "geom_only": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9],
    "f2": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12, 13],
    "f2_phase": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12, 13],
    "raw_plus_phase": [0, 1, 2, 3, 4, 5, 10, 11, 12, 13],
    "f2_only": [0, 1, 2, 3, 4, 5, 10, 11, 12, 13],
    "phase_only": [0, 1, 2, 3, 4, 5, 10, 11, 12, 13],
    "f3": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17],
    "f3_material": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17],
    "raw_plus_material": [0, 1, 2, 3, 4, 5, 10, 14, 15, 16, 17],
    "f3_only": [0, 1, 2, 3, 4, 5, 10, 14, 15, 16, 17],
    "material_only": [0, 1, 2, 3, 4, 5, 10, 14, 15, 16, 17],
    "f4": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24],
    "f4_layer": [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24],
    "raw_plus_layer": [0, 1, 2, 3, 4, 5, 10, 20, 21, 22, 23, 24],
    "f4_only": [0, 1, 2, 3, 4, 5, 10, 20, 21, 22, 23, 24],
    "layer_only": [0, 1, 2, 3, 4, 5, 10, 20, 21, 22, 23, 24],
    "raw_plus_endpoint_material": [0, 1, 2, 3, 4, 5, 10, 18, 19],
    "f5_only": [0, 1, 2, 3, 4, 5, 10, 18, 19],
    "endpoint_material_only": [0, 1, 2, 3, 4, 5, 10, 18, 19],
    "full": list(range(25)),
    "f5": list(range(25)),
    "f5_full": list(range(25)),
}

FEATURE_GROUP_DESCRIPTIONS: dict[str, str] = {
    "f0_raw": "raw receiver/source coordinates plus frequency",
    "f1_geom": "f0_raw plus source-receiver deltas and distance",
    "raw_plus_geom": "f0_raw plus source-receiver deltas and distance",
    "f1_only": "f0_raw plus source-receiver deltas and distance",
    "f2_phase": "f1_geom plus straight-path phase proxy",
    "raw_plus_phase": "f0_raw plus straight-path phase proxy",
    "f2_only": "f0_raw plus straight-path phase proxy",
    "f3_material": "f2_phase plus effective material descriptors",
    "raw_plus_material": "f0_raw plus effective material descriptors",
    "f3_only": "f0_raw plus effective material descriptors",
    "f4_layer": "f3_material plus straight-path layer fractions",
    "raw_plus_layer": "f0_raw plus straight-path layer fractions",
    "f4_only": "f0_raw plus straight-path layer fractions",
    "raw_plus_endpoint_material": "f0_raw plus source and receiver material ids",
    "f5_only": "f0_raw plus source and receiver material ids",
    "full": "all features",
}


def feature_dim_for_group(feature_group: str) -> int:
    key = feature_group.lower()
    if key not in FEATURE_GROUPS:
        choices = ", ".join(sorted(FEATURE_GROUPS))
        raise ValueError(f"Unknown feature_group={feature_group!r}. Choices: {choices}")
    return len(FEATURE_GROUPS[key])


def _select_feature_group(features: torch.Tensor, feature_group: str) -> torch.Tensor:
    key = feature_group.lower()
    if key not in FEATURE_GROUPS:
        choices = ", ".join(sorted(FEATURE_GROUPS))
        raise ValueError(f"Unknown feature_group={feature_group!r}. Choices: {choices}")
    idx = torch.tensor(FEATURE_GROUPS[key], device=features.device, dtype=torch.long)
    return features.index_select(1, idx)


def full_layered_path_features(raw: torch.Tensor, cfg: AcousticConfig, samples: int = 48) -> torch.Tensor:
    """Return all propagation descriptors for each source-receiver pair.

    raw columns are x, y, z, freq, xs, ys, zs in millimetres/Hz. Layer membership is
    estimated by sampling the straight source-receiver segment through the elliptical
    cross-section used in the COMSOL model.
    """
    device = raw.device
    x, y, z, f, xs, ys, zs = [raw[:, i] for i in range(7)]
    dx = x - xs
    dy = y - ys
    dz = z - zs
    dist_mm = torch.sqrt(dx.pow(2) + dy.pow(2) + dz.pow(2) + 1.0e-9)
    dist_m = dist_mm * 1.0e-3

    t = torch.linspace(0.0, 1.0, samples, device=device).view(1, samples)
    px = xs[:, None] + dx[:, None] * t
    py = ys[:, None] + dy[:, None] * t
    mid = point_material_id(px.reshape(-1), py.reshape(-1), cfg).view(-1, samples)
    fractions = torch.stack([(mid == i).float().mean(dim=1) for i in range(5)], dim=1)

    c_table, rho_table, z_table = material_tables(cfg, device)
    c_eff = 1.0 / torch.clamp((fractions / c_table).sum(dim=1), min=1.0e-9)
    rho_eff = (fractions * rho_table).sum(dim=1)
    z_eff = (fractions * z_table).sum(dim=1)
    travel_time = dist_m / torch.clamp(c_eff, min=1.0)
    phase_proxy = 2.0 * torch.pi * f * travel_time
    attenuation_proxy = dist_m / torch.clamp(z_eff / z_table[4], min=1.0e-6)
    src_mat = point_material_id(xs, ys, cfg).float() / 4.0
    rec_mat = point_material_id(x, y, cfg).float() / 4.0

    coord_scale = torch.tensor([cfg.a3_mm, cfg.b3_mm, cfg.hcalc_mm / 2.0], device=device)
    geom = torch.stack([
        x / coord_scale[0], y / coord_scale[1], z / coord_scale[2],
        xs / coord_scale[0], ys / coord_scale[1], zs / coord_scale[2],
        dx / (2.0 * coord_scale[0]), dy / (2.0 * coord_scale[1]), dz / cfg.hcalc_mm,
        dist_mm / 250.0,
        f / 1200.0,
        torch.sin(phase_proxy), torch.cos(phase_proxy), phase_proxy / (2.0 * torch.pi * 1200.0 * 0.25 / 1540.0),
        c_eff / 1700.0, rho_eff / 1200.0, torch.log10(torch.clamp(z_eff, min=1.0)) / 7.0,
        attenuation_proxy,
        src_mat, rec_mat,
    ], dim=1)
    return torch.cat([geom, fractions], dim=1)


def layered_path_features(raw: torch.Tensor, cfg: AcousticConfig, samples: int = 48) -> torch.Tensor:
    full = full_layered_path_features(raw, cfg, samples=samples)
    return _select_feature_group(full, cfg.feature_group)


def effective_wavenumber(raw: torch.Tensor, cfg: AcousticConfig) -> torch.Tensor:
    feats = full_layered_path_features(raw, cfg)
    c_eff = feats[:, 14] * 1700.0
    freq = raw[:, 3]
    return 2.0 * torch.pi * freq / torch.clamp(c_eff, min=1.0)
