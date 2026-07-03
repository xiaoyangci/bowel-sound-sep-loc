from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


WORK_ROOT = Path(__file__).resolve().parents[1]
MLP_ROOT = WORK_ROOT / "mlp"
if MLP_ROOT.exists():
    sys.path.insert(0, str(MLP_ROOT))

from mlp_acoustics.config import AcousticConfig, Material
from mlp_acoustics.multi_sensor import (
    MultiFeatureNormalizer,
    MultiOutputNormalizer,
    MultiSensorAcousticNet,
    SourceSensorCoordinateDecoderNet,
    SourceSensorDecoderNet,
    _feature_from_rows,
    _sensor_coords_from_rows,
)


@dataclass
class SensorTemplate:
    freqs: np.ndarray
    sensor_rows: list[dict[str, str]]


def load_config(payload: dict) -> AcousticConfig:
    cfg = AcousticConfig()
    for key, value in payload.items():
        if key == "materials":
            cfg.materials = {name: Material(**mat) for name, mat in value.items()}
        elif key in {"data_root", "output_dir"} and value is not None:
            setattr(cfg, key, Path(value))
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def read_target9_template(path: Path) -> SensorTemplate:
    by_freq: dict[float, list[dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            point = int(row["point_index"])
            if 1 <= point <= 9:
                by_freq.setdefault(float(row["freq_hz"]), []).append(row)
    if not by_freq:
        raise ValueError(f"No target9 rows found in template {path}")
    freqs = np.asarray(sorted(by_freq), dtype=np.float64)
    first_rows = sorted(by_freq[float(freqs[0])], key=lambda item: int(item["point_index"]))
    if [int(row["point_index"]) for row in first_rows] != list(range(1, 10)):
        raise ValueError(f"Template {path} does not contain point_index 1..9 at frequency {freqs[0]}")
    return SensorTemplate(freqs=freqs, sensor_rows=first_rows)


class MlpTransferPredictor:
    def __init__(
        self,
        checkpoint: Path,
        template_csv: Path,
        batch_size: int = 512,
        device: str = "auto",
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.template = read_target9_template(template_csv)

        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.cfg = load_config(ckpt.get("config", {}))
        self.feature_group = ckpt.get("multi_feature_group", "source_geom")
        self.architecture = ckpt.get("architecture", "joint_mlp")
        self.normalizer = MultiOutputNormalizer(**ckpt["normalizer"])
        self.feature_normalizer = MultiFeatureNormalizer(**ckpt.get("feature_normalizer", {"enabled": False}))
        feature_dim = int(ckpt.get("feature_dim", len(self.feature_normalizer.x_mean or [])))

        if self.architecture == "joint_mlp":
            self.model = MultiSensorAcousticNet(self.cfg, feature_dim=feature_dim)
        elif self.architecture == "source_sensor_decoder":
            self.model = SourceSensorDecoderNet(self.cfg, feature_dim=feature_dim)
        elif self.architecture == "source_sensor_coord_decoder":
            self.model = SourceSensorCoordinateDecoderNet(self.cfg, feature_dim=feature_dim)
        else:
            raise ValueError(f"Unknown MLP architecture={self.architecture!r}")
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device)
        self.model.eval()

    def _rows_for_source_freq(self, xs_mm: float, ys_mm: float, zs_mm: float, freq_hz: float) -> list[dict[str, str]]:
        rows = []
        for sensor in self.template.sensor_rows:
            row = dict(sensor)
            row["xs_mm"] = str(float(xs_mm))
            row["ys_mm"] = str(float(ys_mm))
            row["zs_mm"] = str(float(zs_mm))
            row["freq_hz"] = str(float(freq_hz))
            rows.append(row)
        return rows

    def predict(self, xs_mm: float, ys_mm: float, zs_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features = []
        sensor_coords = []
        for freq in self.template.freqs:
            rows = self._rows_for_source_freq(xs_mm, ys_mm, zs_mm, float(freq))
            features.append(_feature_from_rows(rows, self.feature_group))
            sensor_coords.append(_sensor_coords_from_rows(rows))
        x = torch.tensor(np.stack(features, axis=0), dtype=torch.float32)
        coords = torch.tensor(np.stack(sensor_coords, axis=0), dtype=torch.float32)
        x = self.feature_normalizer.encode_x(x)

        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, x.shape[0], self.batch_size):
                xb = x[start:start + self.batch_size].to(self.device)
                cb = coords[start:start + self.batch_size].to(self.device)
                if self.architecture == "source_sensor_coord_decoder":
                    out = self.model(xb, cb)
                else:
                    out = self.model(xb)
                phys = self.normalizer.decode_y(out).cpu().numpy()
                preds.append(phys)
        pred = np.concatenate(preds, axis=0)
        h = pred[..., 0].T + 1j * pred[..., 1].T
        coord = np.asarray([xs_mm, ys_mm, zs_mm], dtype=np.float32)
        return self.template.freqs.copy(), h.astype(np.complex64), coord


def write_transfer_csv(path: Path, freqs: np.ndarray, h: np.ndarray, coord: np.ndarray, template_csv: Path) -> None:
    template = read_target9_template(template_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "point_index", "x_mm", "y_mm", "z_mm", "freq_hz",
        "xs_mm", "ys_mm", "zs_mm", "real", "imag",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for fi, freq in enumerate(freqs):
            for sensor_idx, sensor in enumerate(template.sensor_rows):
                writer.writerow({
                    "point_index": int(sensor["point_index"]),
                    "x_mm": float(sensor["x_mm"]),
                    "y_mm": float(sensor["y_mm"]),
                    "z_mm": float(sensor["z_mm"]),
                    "freq_hz": float(freq),
                    "xs_mm": float(coord[0]),
                    "ys_mm": float(coord[1]),
                    "zs_mm": float(coord[2]),
                    "real": float(h[sensor_idx, fi].real),
                    "imag": float(h[sensor_idx, fi].imag),
                })
