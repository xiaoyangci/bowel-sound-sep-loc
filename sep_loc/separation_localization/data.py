from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def coord_scale() -> np.ndarray:
    return np.asarray([144.0, 104.0, 105.0], dtype=np.float32)


class SepLocDataset(Dataset):
    def __init__(self, root: Path, split: str):
        self.root = root
        self.split = split
        self.files = sorted((root / split).glob("sample_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No samples found under {root / split}")
        self.metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        self.n_sources = int(self.metadata.get("n_sources", len(self.metadata.get("source_ids", []))))
        if self.n_sources <= 0:
            with np.load(self.files[0]) as item:
                self.n_sources = int(item["sources"].shape[0])
        with np.load(self.files[0]) as item:
            self.has_dry_sources = "dry_sources" in item
        self.scale = coord_scale()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = np.load(self.files[index])
        coords_mm = item["coords_mm"].astype(np.float32)
        dry_sources = item["dry_sources"].astype(np.float32) if "dry_sources" in item else np.zeros((item["sources"].shape[0], item["sources"].shape[-1]), dtype=np.float32)
        sample = {
            "mixture": torch.tensor(item["mixture"], dtype=torch.float32),
            "sources": torch.tensor(item["sources"], dtype=torch.float32),
            "dry_sources": torch.tensor(dry_sources, dtype=torch.float32),
            "coords_mm": torch.tensor(coords_mm, dtype=torch.float32),
            "coords_norm": torch.tensor(coords_mm / self.scale[None, :], dtype=torch.float32),
            "delays": torch.tensor(item["delays"], dtype=torch.long),
            "gains": torch.tensor(item["gains"], dtype=torch.float32),
        }
        return sample
