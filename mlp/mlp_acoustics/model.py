from __future__ import annotations

import math

import torch
from torch import nn


class FourierFeatures(nn.Module):
    """Sin/cos Fourier feature expansion used by the final multi-sensor MLP."""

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
    """Small residual MLP block shared by the multi-sensor surrogate variants."""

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
