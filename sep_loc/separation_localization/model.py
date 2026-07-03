from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DualPathRNNBlock(nn.Module):
    """Local/global sequence modeling block used by the final DPRNN separator."""

    def __init__(self, channels: int, chunk_size: int = 64, hop_size: int = 32, dropout: float = 0.05):
        super().__init__()
        if chunk_size <= 1:
            raise ValueError(f"chunk_size must be > 1, got {chunk_size}")
        if hop_size <= 0 or hop_size > chunk_size:
            raise ValueError(f"hop_size must be in [1, chunk_size], got {hop_size}")
        self.chunk_size = chunk_size
        self.hop_size = hop_size
        rnn_hidden = max(channels // 2, 1)
        self.intra_rnn = nn.GRU(channels, rnn_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.intra_proj = nn.Linear(rnn_hidden * 2, channels)
        self.intra_norm = nn.LayerNorm(channels)
        self.inter_rnn = nn.GRU(channels, rnn_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.inter_proj = nn.Linear(rnn_hidden * 2, channels)
        self.inter_norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def _pad_for_chunks(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        n_times = x.shape[-1]
        if n_times < self.chunk_size:
            pad = self.chunk_size - n_times
        else:
            remainder = (n_times - self.chunk_size) % self.hop_size
            pad = 0 if remainder == 0 else self.hop_size - remainder
        if pad > 0:
            x = F.pad(x, (0, pad))
        return x, n_times

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _ = x.shape
        padded, n_times = self._pad_for_chunks(x)
        chunks = padded.unfold(dimension=2, size=self.chunk_size, step=self.hop_size)
        n_chunks = chunks.shape[2]

        intra = chunks.permute(0, 2, 3, 1).reshape(batch_size * n_chunks, self.chunk_size, channels)
        intra_out, _ = self.intra_rnn(intra)
        intra = self.intra_norm(intra + self.dropout(self.intra_proj(intra_out)))
        chunks = intra.view(batch_size, n_chunks, self.chunk_size, channels)

        inter = chunks.permute(0, 2, 1, 3).reshape(batch_size * self.chunk_size, n_chunks, channels)
        inter_out, _ = self.inter_rnn(inter)
        inter = self.inter_norm(inter + self.dropout(self.inter_proj(inter_out)))
        chunks = inter.view(batch_size, self.chunk_size, n_chunks, channels).permute(0, 3, 2, 1)

        out = torch.zeros_like(padded)
        denom = torch.zeros(batch_size, 1, padded.shape[-1], device=x.device, dtype=x.dtype)
        for idx in range(n_chunks):
            start = idx * self.hop_size
            end = start + self.chunk_size
            out[..., start:end] = out[..., start:end] + chunks[:, :, idx, :]
            denom[..., start:end] = denom[..., start:end] + 1
        out = out / torch.clamp(denom, min=1.0)
        return x + out[..., :n_times]


class DPRNNSeparator(nn.Module):
    """Stacked DPRNN separator in Conv-TasNet latent space."""

    def __init__(self, channels: int, depth: int, chunk_size: int = 64, hop_size: int = 32, dropout: float = 0.05):
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                DualPathRNNBlock(
                    channels=channels,
                    chunk_size=chunk_size,
                    hop_size=hop_size,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


def _match_time_length(x: torch.Tensor, n_times: int) -> torch.Tensor:
    if x.shape[-1] > n_times:
        return x[..., :n_times]
    if x.shape[-1] < n_times:
        return F.pad(x, (0, n_times - x.shape[-1]))
    return x


class ConvTasNetDPRNNSepLoc(nn.Module):
    """
    Final short-time bowel-sound separation/localization model.

    Input:
        9-channel mixed sensor waveform, shape [B, 9, T].
    Outputs:
        per-source 9-sensor contribution, dry-source waveform, and normalized 3D coordinate.
    """

    def __init__(
        self,
        n_sensors: int = 9,
        n_sources: int = 3,
        hidden: int = 128,
        depth: int = 8,
        dropout: float = 0.05,
        encoder_dim: int | None = None,
        encoder_kernel: int = 32,
        encoder_stride: int = 16,
        dprnn_chunk_size: int = 64,
        dprnn_hop_size: int = 32,
        mask_nonlinear: str = "sigmoid",
        detach_loc_backbone: bool = True,
    ):
        super().__init__()
        if encoder_kernel <= 1:
            raise ValueError(f"encoder_kernel must be > 1, got {encoder_kernel}")
        if encoder_stride <= 0:
            raise ValueError(f"encoder_stride must be positive, got {encoder_stride}")
        if mask_nonlinear not in {"sigmoid", "relu"}:
            raise ValueError(f"mask_nonlinear must be 'sigmoid' or 'relu', got {mask_nonlinear}")
        self.n_sensors = n_sensors
        self.n_sources = n_sources
        self.encoder_dim = int(encoder_dim or hidden)
        self.encoder_kernel = encoder_kernel
        self.encoder_stride = encoder_stride
        self.mask_nonlinear = mask_nonlinear
        self.detach_loc_backbone = detach_loc_backbone

        self.encoder = nn.Conv1d(
            n_sensors,
            self.encoder_dim,
            kernel_size=encoder_kernel,
            stride=encoder_stride,
            padding=encoder_kernel // 2,
            bias=False,
        )
        self.bottleneck = nn.Sequential(
            nn.GroupNorm(1, self.encoder_dim),
            nn.Conv1d(self.encoder_dim, hidden, kernel_size=1),
        )
        self.separator = DPRNNSeparator(
            channels=hidden,
            depth=depth,
            chunk_size=dprnn_chunk_size,
            hop_size=dprnn_hop_size,
            dropout=dropout,
        )
        self.mask_head = nn.Conv1d(hidden, n_sources * self.encoder_dim, kernel_size=1)
        self.sensor_decoder = nn.ConvTranspose1d(
            self.encoder_dim,
            n_sensors,
            kernel_size=encoder_kernel,
            stride=encoder_stride,
            padding=encoder_kernel // 2,
            bias=False,
        )
        self.dry_decoder = nn.ConvTranspose1d(
            self.encoder_dim,
            1,
            kernel_size=encoder_kernel,
            stride=encoder_stride,
            padding=encoder_kernel // 2,
            bias=False,
        )

        self.source_loc_features = nn.Conv1d(hidden, n_sources * hidden, kernel_size=1)
        self.source_loc_head = nn.Sequential(
            nn.LayerNorm(hidden + 2 * n_sensors),
            nn.Linear(hidden + 2 * n_sensors, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, mixture: torch.Tensor) -> dict[str, torch.Tensor]:
        n_times = mixture.shape[-1]
        encoded = F.relu(self.encoder(mixture))
        latent = self.separator(self.bottleneck(encoded))
        masks = self.mask_head(latent).view(
            mixture.shape[0],
            self.n_sources,
            self.encoder_dim,
            encoded.shape[-1],
        )
        masks = torch.sigmoid(masks) if self.mask_nonlinear == "sigmoid" else F.relu(masks)
        source_latents = masks * encoded.unsqueeze(1)

        separated = self.sensor_decoder(source_latents.reshape(-1, self.encoder_dim, encoded.shape[-1]))
        separated = _match_time_length(separated, n_times)
        separated = separated.view(mixture.shape[0], self.n_sources, self.n_sensors, n_times)

        dry_sources = self.dry_decoder(source_latents.reshape(-1, self.encoder_dim, encoded.shape[-1]))
        dry_sources = _match_time_length(dry_sources, n_times)
        dry_sources = dry_sources.view(mixture.shape[0], self.n_sources, n_times)

        loc_latent = latent.detach() if self.detach_loc_backbone else latent
        loc_sources = separated.detach() if self.detach_loc_backbone else separated
        source_features = self.source_loc_features(loc_latent).view(
            mixture.shape[0],
            self.n_sources,
            -1,
            loc_latent.shape[-1],
        )
        source_features = source_features.mean(dim=-1)
        sensor_rms = torch.sqrt(loc_sources.pow(2).mean(dim=-1) + 1.0e-8)
        sensor_abs = loc_sources.abs().mean(dim=-1)
        sensor_rms = sensor_rms / torch.clamp(sensor_rms.mean(dim=-1, keepdim=True), min=1.0e-6)
        sensor_abs = sensor_abs / torch.clamp(sensor_abs.mean(dim=-1, keepdim=True), min=1.0e-6)
        loc_input = torch.cat([source_features, sensor_rms, sensor_abs], dim=-1)
        coords_norm = self.source_loc_head(loc_input.reshape(mixture.shape[0] * self.n_sources, -1))
        coords_norm = coords_norm.view(mixture.shape[0], self.n_sources, 3)
        return {"sources": separated, "dry_sources": dry_sources, "coords_norm": coords_norm}


def build_sep_loc_model(**kwargs) -> nn.Module:
    return ConvTasNetDPRNNSepLoc(**kwargs)
