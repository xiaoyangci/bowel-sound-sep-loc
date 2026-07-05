from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class AcousticConfig:
    data_root: Path = Path("data")
    sensor_set: str = "9sensors"
    output_dir: Path = Path("runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150")
    split_policy: str = "group_stratified"
    source_split_file: Path | None = None
    seed: int = 2026

    # Source-level train/val/test split.
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    split_round_digits: int = 6
    min_train_groups_per_region: int = 1
    max_train_sources: int | None = None

    # Training.
    batch_sources: int = 1
    epochs: int = 150
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-5
    grad_clip: float = 1.0
    num_workers: int = 0
    patience: int = 0
    min_delta: float = 0.0

    # Multi-output acoustic loss.
    complex_weight: float = 1.0
    log_abs_weight: float = 0.35
    phase_weight: float = 0.35

    # Network.
    hidden_dim: int = 256
    depth: int = 6
    fourier_bands: int = 8
    dropout: float = 0.05
    standardize_features: bool = False


def config_from_args(args) -> AcousticConfig:
    cfg = AcousticConfig()
    for key, value in vars(args).items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg
