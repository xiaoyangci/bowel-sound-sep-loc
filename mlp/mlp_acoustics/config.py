from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Material:
    name: str
    c_mps: float
    rho_kgm3: float

    @property
    def impedance(self) -> float:
        return self.c_mps * self.rho_kgm3


@dataclass
class AcousticConfig:
    data_root: Path = Path("data")
    sensor_set: str = "allsensors"
    output_dir: Path = Path("runs/layered_acoustic")
    split_policy: str = "group_stratified"
    source_split_file: Path | None = None
    seed: int = 2026

    # COMSOL geometry, millimetres. Values are read from base_iter.java.
    a0_mm: float = 100.0
    b0_mm: float = 60.0
    muscle_thickness_mm: float = 20.0
    fat_thickness_mm: float = 20.0
    skin_thickness_mm: float = 4.0
    source_radius_mm: float = 6.0
    hcalc_mm: float = 210.0

    # Training.
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    split_round_digits: int = 6
    min_train_groups_per_region: int = 1
    batch_sources: int = 1
    epochs: int = 80
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-5
    grad_clip: float = 1.0
    num_workers: int = 0
    max_train_sources: int | None = None
    patience: int = 0
    min_delta: float = 0.0

    # Loss weights. The target sensors are point_index 1..9 in both datasets.
    target_sensor_weight: float = 6.0
    layer_weights: str = ""
    exclude_layers: str = ""
    complex_weight: float = 1.0
    log_abs_weight: float = 0.35
    phase_weight: float = 0.35
    amplitude_balance_alpha: float = 0.0
    amplitude_balance_eps: float = 1.0e-8
    helmholtz_weight: float = 1.0e-4
    reciprocity_weight: float = 0.0

    # Network.
    hidden_dim: int = 256
    depth: int = 6
    fourier_bands: int = 8
    dropout: float = 0.05
    feature_group: str = "full"
    standardize_features: bool = False

    materials: dict[str, Material] = field(default_factory=lambda: {
        "air": Material("air", 343.0, 1.225),
        "skin": Material("skin", 1613.0, 1120.0),
        "fat": Material("fat", 1478.0, 950.0),
        "muscle": Material("muscle", 1547.0, 1050.0),
        "cavity": Material("cavity", 1540.0, 1000.0),
    })

    @property
    def a1_mm(self) -> float:
        return self.a0_mm + self.muscle_thickness_mm

    @property
    def b1_mm(self) -> float:
        return self.b0_mm + self.muscle_thickness_mm

    @property
    def a2_mm(self) -> float:
        return self.a1_mm + self.fat_thickness_mm

    @property
    def b2_mm(self) -> float:
        return self.b1_mm + self.fat_thickness_mm

    @property
    def a3_mm(self) -> float:
        return self.a2_mm + self.skin_thickness_mm

    @property
    def b3_mm(self) -> float:
        return self.b2_mm + self.skin_thickness_mm


def config_from_args(args) -> AcousticConfig:
    cfg = AcousticConfig()
    for key, value in vars(args).items():
        if value is not None and hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg
