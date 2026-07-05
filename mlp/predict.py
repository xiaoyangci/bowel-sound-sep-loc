from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch

from mlp_acoustics.config import AcousticConfig
from mlp_acoustics.multi_sensor import (
    MultiFeatureNormalizer,
    MultiOutputNormalizer,
    MultiSensorAcousticNet,
    MultiSensorDataset,
    SourceSensorCoordinateDecoderNet,
    SourceSensorDecoderNet,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict target-9 acoustic transfer responses for a CSV template.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def load_config(payload: dict) -> AcousticConfig:
    cfg = AcousticConfig()
    for key, value in payload.items():
        if key in {"data_root", "output_dir", "source_split_file"} and value is not None:
            setattr(cfg, key, Path(value))
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        return list(reader), fieldnames


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_fields = fieldnames + ["pred_real", "pred_imag", "pred_abs", "pred_arg"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)


def add_prediction(row: dict[str, str], real: float, imag: float) -> None:
    row["pred_real"] = real
    row["pred_imag"] = imag
    row["pred_abs"] = (real * real + imag * imag) ** 0.5
    row["pred_arg"] = float(torch.atan2(torch.tensor(imag), torch.tensor(real)))


def make_model(ckpt: dict, cfg: AcousticConfig, feature_dim: int) -> torch.nn.Module:
    architecture = ckpt.get("architecture", "joint_mlp")
    if architecture == "joint_mlp":
        return MultiSensorAcousticNet(cfg, feature_dim=feature_dim)
    if architecture == "source_sensor_decoder":
        return SourceSensorDecoderNet(cfg, feature_dim=feature_dim)
    if architecture == "source_sensor_coord_decoder":
        return SourceSensorCoordinateDecoderNet(cfg, feature_dim=feature_dim)
    raise ValueError(f"Unknown checkpoint architecture={architecture!r}")


def forward_model(model: torch.nn.Module, batch: dict[str, torch.Tensor], architecture: str) -> torch.Tensor:
    if architecture == "source_sensor_coord_decoder":
        return model(batch["features"], batch["sensor_coords"])
    return model(batch["features"])


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt.get("model_type") != "multi_sensor_target9":
        raise ValueError("predict.py only supports final multi_sensor_target9 checkpoints")

    cfg = load_config(ckpt.get("config", {}))
    feature_group = ckpt.get("multi_feature_group", "source_geom")
    architecture = ckpt.get("architecture", "joint_mlp")
    normalizer = MultiOutputNormalizer(**ckpt["normalizer"])
    feature_normalizer = MultiFeatureNormalizer(**ckpt.get("feature_normalizer", {"enabled": False}))
    feature_dim = int(ckpt.get("feature_dim") or len(feature_normalizer.x_mean or []))
    if feature_dim <= 0:
        raise ValueError("Checkpoint does not contain feature_dim and feature normalizer is unavailable")

    rows, fieldnames = read_rows(args.input_csv)
    dataset = MultiSensorDataset([args.input_csv], feature_group, normalizer, feature_normalizer)
    batch = dataset[0]
    model = make_model(ckpt, cfg, feature_dim)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        pred = normalizer.decode_y(forward_model(model, batch, architecture)).numpy()

    row_lookup: dict[float, dict[int, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        point = int(row["point_index"])
        if point <= 9:
            row_lookup[float(row["freq_hz"])][point] = row

    for freq_index, freq in enumerate(sorted(row_lookup)):
        points = row_lookup[freq]
        if sorted(points) != list(range(1, 10)):
            raise ValueError(f"{args.input_csv} frequency={freq} does not contain complete target9 rows")
        for sensor_index, point in enumerate(range(1, 10)):
            real = float(pred[freq_index, sensor_index, 0])
            imag = float(pred[freq_index, sensor_index, 1])
            add_prediction(points[point], real, imag)

    write_rows(args.output_csv, rows, fieldnames)


if __name__ == "__main__":
    main()
