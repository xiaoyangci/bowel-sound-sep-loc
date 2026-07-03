from __future__ import annotations

import math

import torch
from torch import nn

from .config import AcousticConfig
from .physics import feature_dim_for_group, layered_path_features


class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int, bands: int):
        super().__init__()
        freq = 2.0 ** torch.arange(bands, dtype=torch.float32) * math.pi
        self.register_buffer("freq", freq)
        self.out_dim = in_dim * (1 + 2 * bands)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = x.unsqueeze(-1) * self.freq
        enc = torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1).flatten(1)
        return torch.cat([x, enc], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LayeredAcousticNet(nn.Module):
    """Complex pressure surrogate conditioned on source, receiver, frequency and layers."""

    def __init__(self, cfg: AcousticConfig, feature_dim: int | None = None):
        super().__init__()
        self.cfg = cfg
        feature_dim = feature_dim or feature_dim_for_group(cfg.feature_group)
        self.encoder = FourierFeatures(feature_dim, cfg.fourier_bands)
        self.input = nn.Linear(self.encoder.out_dim, cfg.hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(cfg.hidden_dim, cfg.dropout) for _ in range(cfg.depth)])
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim // 2, 2),
        )

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        x = self.input(self.encoder(features))
        x = self.blocks(x)
        return self.head(x)

    def forward_raw(self, raw: torch.Tensor) -> torch.Tensor:
        return self.forward_features(layered_path_features(raw, self.cfg))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.forward_features(features)
