from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from mlp_acoustics.config import AcousticConfig, Material
from mlp_acoustics.data import FeatureNormalizer, Normalizer, RAW_COLUMNS
from mlp_acoustics.model import LayeredAcousticNet
from mlp_acoustics.physics import layered_path_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict complex sensor response for source/receiver/frequency rows.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def load_config(payload: dict) -> AcousticConfig:
    cfg = AcousticConfig()
    for key, value in payload.items():
        if key == "materials":
            cfg.materials = {name: Material(**mat) for name, mat in value.items()}
        elif key in {"data_root", "output_dir"}:
            setattr(cfg, key, Path(value))
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = load_config(ckpt.get("config", {}))
    normalizer = Normalizer(**ckpt["normalizer"])
    feature_normalizer = FeatureNormalizer(**ckpt.get("feature_normalizer", {"enabled": False}))
    model = LayeredAcousticNet(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    rows = []
    with args.input_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            rows.append(row)
    raw = torch.tensor([[float(row[col]) for col in RAW_COLUMNS] for row in rows], dtype=torch.float32)
    with torch.no_grad():
        features = feature_normalizer.encode_x(layered_path_features(raw, cfg))
        pred_t = normalizer.decode_y(model(features))
        phase_t = torch.atan2(pred_t[:, 1], pred_t[:, 0])
        pred = pred_t.numpy()
        phase = phase_t.numpy()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_fields = fieldnames + ["pred_real", "pred_imag", "pred_abs", "pred_arg"]
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields)
        writer.writeheader()
        for row, value, arg in zip(rows, pred, phase):
            real = float(value[0])
            imag = float(value[1])
            row = dict(row)
            row.update({
                "pred_real": real,
                "pred_imag": imag,
                "pred_abs": (real * real + imag * imag) ** 0.5,
                "pred_arg": float(arg),
            })
            writer.writerow(row)


if __name__ == "__main__":
    main()
