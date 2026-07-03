from __future__ import annotations

import json
import random
import re
import csv
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import AcousticConfig
from .physics import layered_path_features, point_material_id


RAW_COLUMNS = ["x_mm", "y_mm", "z_mm", "freq_hz", "xs_mm", "ys_mm", "zs_mm"]
TARGET_COLUMNS = ["real", "imag"]
LAYER_WEIGHT_ALIASES = {
    "target": "target9",
    "targets": "target9",
    "target9": "target9",
    "9sensor": "target9",
    "9sensors": "target9",
    "air": "air_or_outside",
    "outside": "air_or_outside",
    "air_or_outside": "air_or_outside",
    "skin": "skin",
    "fat": "fat",
    "muscle": "muscle",
    "cavity": "cavity",
    "far": "far_field",
    "far_field": "far_field",
}


def iter_clean_csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {path}")
        for row in reader:
            yield {str(key).strip(): value for key, value in row.items() if key is not None}


def parse_layer_weights(spec: str | None) -> dict[str, float]:
    if not spec:
        return {}
    weights: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Layer weight item must look like layer=value, got {item!r}")
        raw_name, raw_value = item.split("=", 1)
        key = raw_name.strip().lower().replace("-", "_")
        if key not in LAYER_WEIGHT_ALIASES:
            choices = ", ".join(sorted(LAYER_WEIGHT_ALIASES))
            raise ValueError(f"Unknown layer weight name {raw_name!r}. Choices/aliases: {choices}")
        weights[LAYER_WEIGHT_ALIASES[key]] = float(raw_value)
    return weights


def parse_layer_names(spec: str | None) -> set[str]:
    if not spec:
        return set()
    layers: set[str] = set()
    for item in spec.split(","):
        key = item.strip().lower().replace("-", "_")
        if not key:
            continue
        if key not in LAYER_WEIGHT_ALIASES:
            choices = ", ".join(sorted(LAYER_WEIGHT_ALIASES))
            raise ValueError(f"Unknown layer name {item!r}. Choices/aliases: {choices}")
        layer = LAYER_WEIGHT_ALIASES[key]
        if layer == "far_field":
            layers.update({"target9", "air_or_outside"})
        else:
            layers.add(layer)
    return layers


def material_id_to_layer(material_id: int) -> str:
    return {
        0: "air_or_outside",
        1: "skin",
        2: "fat",
        3: "muscle",
        4: "cavity",
    }[int(material_id)]


def row_layer(row: dict[str, str], cfg: AcousticConfig) -> str:
    point = int(row["point_index"])
    if point <= 9:
        return "target9"
    x = torch.tensor([float(row["x_mm"])], dtype=torch.float32)
    y = torch.tensor([float(row["y_mm"])], dtype=torch.float32)
    return material_id_to_layer(int(point_material_id(x, y, cfg).item()))


@dataclass
class Normalizer:
    y_mean: list[float]
    y_std: list[float]

    def encode_y(self, y: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.y_mean, dtype=y.dtype, device=y.device)
        std = torch.tensor(self.y_std, dtype=y.dtype, device=y.device)
        return (y - mean) / std

    def decode_y(self, y: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.y_mean, dtype=y.dtype, device=y.device)
        std = torch.tensor(self.y_std, dtype=y.dtype, device=y.device)
        return y * std + mean

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


@dataclass
class FeatureNormalizer:
    enabled: bool = False
    x_mean: list[float] | None = None
    x_std: list[float] | None = None

    def encode_x(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if self.x_mean is None or self.x_std is None:
            raise ValueError("FeatureNormalizer is enabled but x_mean/x_std is missing")
        mean = torch.tensor(self.x_mean, dtype=x.dtype, device=x.device)
        std = torch.tensor(self.x_std, dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureNormalizer":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def source_id_from_path(path: Path) -> int:
    match = re.search(r"_(\d+)\.csv$", path.name)
    if not match:
        raise ValueError(f"Cannot parse source id from {path}")
    return int(match.group(1))


def list_source_files(cfg: AcousticConfig) -> list[Path]:
    root = cfg.data_root / cfg.sensor_set
    prefix = cfg.sensor_set
    files = sorted(root.glob(f"{prefix}_*.csv"), key=source_id_from_path)
    if not files:
        files = sorted(root.glob("*.csv"), key=source_id_from_path)
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root}")
    return files


def first_csv_row(path: Path) -> dict[str, str]:
    for row in iter_clean_csv_rows(path):
        return row
    raise ValueError(f"CSV file has no data rows: {path}")


def make_source_group_key(xs_mm: float, ys_mm: float, zs_mm: float, ndigits: int = 6) -> str:
    return (
        f"xabs={round(abs(xs_mm), ndigits)}_"
        f"y={round(ys_mm, ndigits)}_"
        f"zabs={round(abs(zs_mm), ndigits)}"
    )


def get_y_zone(y_mm: float) -> str:
    if y_mm < 0:
        return "y_rear"
    if y_mm < 25:
        return "y_rear_mid"
    if y_mm < 45:
        return "y_front_mid"
    return "y_front"


def get_spatial_zone(x_abs_mm: float, z_abs_mm: float) -> str:
    if x_abs_mm == 0 and z_abs_mm == 0:
        return "center_axis"
    if x_abs_mm == 0:
        return "x_axis"
    if z_abs_mm == 0:
        return "z_axis"
    if x_abs_mm >= 60 and z_abs_mm >= 60:
        return "side_and_upperlower"
    if x_abs_mm >= 60:
        return "side"
    if z_abs_mm >= 60:
        return "upperlower"
    return "inner"


def source_record_from_file(path: Path, cfg: AcousticConfig) -> dict:
    row = first_csv_row(path)
    xs = float(row["xs_mm"])
    ys = float(row["ys_mm"])
    zs = float(row["zs_mm"])
    x_abs = round(abs(xs), cfg.split_round_digits)
    z_abs = round(abs(zs), cfg.split_round_digits)
    return {
        "source_id": source_id_from_path(path),
        "path": path,
        "xs_mm": xs,
        "ys_mm": ys,
        "zs_mm": zs,
        "group_key": make_source_group_key(xs, ys, zs, cfg.split_round_digits),
        "region_label": f"{get_y_zone(ys)}__{get_spatial_zone(x_abs, z_abs)}",
    }


def build_source_records(files: list[Path], cfg: AcousticConfig) -> list[dict]:
    return [source_record_from_file(path, cfg) for path in files]


def _initial_group_stratified_split(groups: list[dict], cfg: AcousticConfig) -> dict[str, str]:
    rng = np.random.default_rng(cfg.seed)
    split_by_group = {group["group_key"]: "train" for group in groups}
    val_ratio = cfg.val_ratio
    test_ratio = max(0.0, 1.0 - cfg.train_ratio - cfg.val_ratio)
    by_region: dict[str, list[dict]] = {}
    for group in groups:
        by_region.setdefault(group["region_label"], []).append(group)

    for region_groups in by_region.values():
        idx = np.arange(len(region_groups))
        rng.shuffle(idx)
        n = len(idx)
        if n <= cfg.min_train_groups_per_region + 1:
            continue

        n_val = int(round(n * val_ratio))
        n_test = int(round(n * test_ratio))
        if n >= 4:
            n_val = max(1, n_val)
            n_test = max(1, n_test)

        while n_val + n_test > n - cfg.min_train_groups_per_region:
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break

        for item in idx[:n_val]:
            split_by_group[region_groups[int(item)]["group_key"]] = "val"
        for item in idx[n_val:n_val + n_test]:
            split_by_group[region_groups[int(item)]["group_key"]] = "test"
    return split_by_group


def _adjust_group_split_ratio(groups: list[dict], split_by_group: dict[str, str], cfg: AcousticConfig) -> dict[str, str]:
    rng = np.random.default_rng(cfg.seed + 1000)
    out = dict(split_by_group)
    group_keys = [group["group_key"] for group in groups]
    n_total = len(group_keys)
    target_val = int(round(n_total * cfg.val_ratio))
    target_test = int(round(n_total * max(0.0, 1.0 - cfg.train_ratio - cfg.val_ratio)))

    def count(split: str) -> int:
        return sum(1 for key in group_keys if out[key] == split)

    def move_random(from_split: str, to_split: str, n_move: int) -> None:
        if n_move <= 0:
            return
        candidates = np.asarray([key for key in group_keys if out[key] == from_split], dtype=object)
        if len(candidates) == 0:
            return
        rng.shuffle(candidates)
        for key in candidates[:min(n_move, len(candidates))]:
            out[str(key)] = to_split

    if count("val") > target_val:
        move_random("val", "train", count("val") - target_val)
    elif count("val") < target_val:
        move_random("train", "val", target_val - count("val"))

    if count("test") > target_test:
        move_random("test", "train", count("test") - target_test)
    elif count("test") < target_test:
        move_random("train", "test", target_test - count("test"))
    return out


def group_stratified_split_map(files: list[Path], cfg: AcousticConfig) -> dict[str, list[int]]:
    records = build_source_records(files, cfg)
    by_group: dict[str, list[dict]] = {}
    for record in records:
        by_group.setdefault(record["group_key"], []).append(record)

    groups = []
    for group_key, members in by_group.items():
        first = members[0]
        groups.append({
            "group_key": group_key,
            "region_label": first["region_label"],
            "source_ids": sorted(member["source_id"] for member in members),
        })
    groups = sorted(groups, key=lambda item: item["group_key"])
    split_by_group = _initial_group_stratified_split(groups, cfg)
    split_by_group = _adjust_group_split_ratio(groups, split_by_group, cfg)

    split_map = {"train": [], "val": [], "test": []}
    for group in groups:
        split_map[split_by_group[group["group_key"]]].extend(group["source_ids"])
    return {key: sorted(value) for key, value in split_map.items()}


def _xlsx_shared_strings(zip_file: zipfile.ZipFile) -> list[str]:
    try:
        raw = zip_file.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(raw)
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    strings = []
    for item in root.findall("a:si", ns):
        parts = [node.text or "" for node in item.findall(".//a:t", ns)]
        strings.append("".join(parts))
    return strings


def _xlsx_sheet_path(zip_file: zipfile.ZipFile, sheet_name: str) -> str:
    ns = {
        "a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    workbook = ET.fromstring(zip_file.read("xl/workbook.xml"))
    rels = ET.fromstring(zip_file.read("xl/_rels/workbook.xml.rels"))
    rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall("rel:Relationship", ns)}
    available = []
    for sheet in workbook.findall("a:sheets/a:sheet", ns):
        name = sheet.attrib.get("name", "")
        available.append(name)
        if name == sheet_name or name.startswith(f"{sheet_name}_"):
            rel_id = sheet.attrib[f"{{{ns['r']}}}id"]
            target = rel_map[rel_id]
            return "xl/" + target.lstrip("/")
    raise ValueError(f"Sheet {sheet_name!r} not found. Available sheets: {available}")


def _cell_col_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    value = 0
    for ch in letters:
        value = value * 26 + ord(ch.upper()) - ord("A") + 1
    return value - 1


def read_xlsx_sheet(path: Path, sheet_name: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as zip_file:
        shared = _xlsx_shared_strings(zip_file)
        sheet_path = _xlsx_sheet_path(zip_file, sheet_name)
        root = ET.fromstring(zip_file.read(sheet_path))
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows: list[list[str]] = []
    for row in root.findall(".//a:sheetData/a:row", ns):
        values: list[str] = []
        for cell in row.findall("a:c", ns):
            col = _cell_col_index(cell.attrib["r"])
            while len(values) <= col:
                values.append("")
            node = cell.find("a:v", ns)
            value = "" if node is None or node.text is None else node.text
            if cell.attrib.get("t") == "s" and value:
                value = shared[int(value)]
            values[col] = value
        rows.append(values)
    if not rows:
        return []
    header = [str(item).strip() for item in rows[0]]
    return [
        {header[i]: row[i] if i < len(row) else "" for i in range(len(header)) if header[i]}
        for row in rows[1:]
    ]


def load_source_split_map(path: Path) -> dict[str, list[int]]:
    if path.suffix.lower() == ".csv":
        rows = list(iter_clean_csv_rows(path))
    elif path.suffix.lower() == ".xlsx":
        rows = read_xlsx_sheet(path, "source_split")
    else:
        raise ValueError(f"Unsupported split file: {path}")

    split_map = {"train": [], "val": [], "test": []}
    for row in rows:
        split = str(row.get("split", "")).strip().lower()
        source_id = row.get("source_id", "")
        if split in split_map and str(source_id).strip():
            split_map[split].append(int(float(source_id)))
    if not any(split_map.values()):
        raise ValueError(f"No source split rows loaded from {path}")
    return split_map


def split_source_files(files: list[Path], cfg: AcousticConfig) -> tuple[list[Path], list[Path], list[Path]]:
    if cfg.split_policy == "from_file":
        if not cfg.source_split_file or not cfg.source_split_file.exists():
            raise FileNotFoundError("--split-policy from_file requires an existing --source-split-file")
        by_id = {source_id_from_path(path): path for path in files}
        split_map = load_source_split_map(cfg.source_split_file)

        def get_files(split: str) -> list[Path]:
            missing = [source_id for source_id in split_map[split] if source_id not in by_id]
            if missing:
                raise FileNotFoundError(f"Split file references missing {cfg.sensor_set} source ids: {missing[:10]}")
            return [by_id[source_id] for source_id in split_map[split]]

        train_files = get_files("train")
        if cfg.max_train_sources:
            train_files = train_files[:cfg.max_train_sources]
        return train_files, get_files("val"), get_files("test")

    if cfg.split_policy == "group_stratified":
        by_id = {source_id_from_path(path): path for path in files}
        split_map = group_stratified_split_map(files, cfg)
        train_files = [by_id[source_id] for source_id in split_map["train"]]
        if cfg.max_train_sources:
            train_files = train_files[:cfg.max_train_sources]
        return (
            train_files,
            [by_id[source_id] for source_id in split_map["val"]],
            [by_id[source_id] for source_id in split_map["test"]],
        )

    if cfg.split_policy != "file_random":
        raise ValueError("split_policy must be one of: group_stratified, from_file, file_random")

    rng = random.Random(cfg.seed)
    files = files[:]
    rng.shuffle(files)
    if cfg.max_train_sources:
        files = files[:cfg.max_train_sources]
    n = len(files)
    n_train = max(1, int(n * cfg.train_ratio))
    n_val = max(1, int(n * cfg.val_ratio))
    return files[:n_train], files[n_train:n_train + n_val], files[n_train + n_val:]


def split_manifest(files: list[Path], cfg: AcousticConfig, train_files: list[Path], val_files: list[Path], test_files: list[Path]) -> dict:
    split_by_id = {}
    for split, split_files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        for path in split_files:
            split_by_id[source_id_from_path(path)] = split
    records = build_source_records(files, cfg)
    group_to_splits: dict[str, set[str]] = {}
    group_to_sources: dict[str, list[int]] = {}
    group_to_region: dict[str, str] = {}
    for record in records:
        split = split_by_id.get(record["source_id"], "unused")
        group_to_splits.setdefault(record["group_key"], set()).add(split)
        group_to_sources.setdefault(record["group_key"], []).append(record["source_id"])
        group_to_region[record["group_key"]] = record["region_label"]
    leaks = [
        {"group_key": key, "splits": sorted(value), "source_ids": sorted(group_to_sources[key])}
        for key, value in group_to_splits.items()
        if len(value - {"unused"}) > 1
    ]
    region_split_summary: dict[str, dict[str, int]] = {}
    for group_key, splits in group_to_splits.items():
        region = group_to_region[group_key]
        effective_splits = sorted(splits - {"unused"}) or ["unused"]
        split = effective_splits[0] if len(effective_splits) == 1 else "leakage"
        region_split_summary.setdefault(region, {"train": 0, "val": 0, "test": 0, "unused": 0, "leakage": 0})
        region_split_summary[region][split] += 1
    return {
        "split_policy": cfg.split_policy,
        "source_split_file": str(cfg.source_split_file) if cfg.source_split_file else None,
        "seed": cfg.seed,
        "train_ratio": cfg.train_ratio,
        "val_ratio": cfg.val_ratio,
        "test_ratio": max(0.0, 1.0 - cfg.train_ratio - cfg.val_ratio),
        "group_count": len(group_to_splits),
        "source_count": len(records),
        "leakage_group_count": len(leaks),
        "leakage_groups": leaks[:20],
        "region_split_summary": dict(sorted(region_split_summary.items())),
    }


def fit_normalizer(files: list[Path], cfg: AcousticConfig | None = None) -> Normalizer:
    count = 0
    sum_y = np.zeros(2, dtype=np.float64)
    sum_y2 = np.zeros(2, dtype=np.float64)
    excluded = parse_layer_names(cfg.exclude_layers) if cfg is not None else set()
    for path in files:
        rows = []
        for row in iter_clean_csv_rows(path):
            if excluded and row_layer(row, cfg) in excluded:
                continue
            rows.append([float(row["real"]), float(row["imag"])])
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        count += arr.shape[0]
        sum_y += arr.sum(axis=0)
        sum_y2 += (arr * arr).sum(axis=0)
    if count == 0:
        raise ValueError("Cannot fit normalizer on an empty training split")
    mean = sum_y / count
    var = np.maximum(sum_y2 / count - mean * mean, 1.0e-24)
    return Normalizer(y_mean=mean.tolist(), y_std=np.sqrt(var).tolist())


def fit_feature_normalizer(files: list[Path], cfg: AcousticConfig) -> FeatureNormalizer:
    if not cfg.standardize_features:
        return FeatureNormalizer(enabled=False)

    count = 0
    sum_x: np.ndarray | None = None
    sum_x2: np.ndarray | None = None
    excluded = parse_layer_names(cfg.exclude_layers)
    for path in files:
        raw_rows = []
        for row in iter_clean_csv_rows(path):
            if excluded and row_layer(row, cfg) in excluded:
                continue
            raw_rows.append([float(row[col]) for col in RAW_COLUMNS])
        if not raw_rows:
            continue
        raw = torch.tensor(np.asarray(raw_rows, dtype=np.float32), dtype=torch.float32)
        features = layered_path_features(raw, cfg).detach().cpu().numpy().astype(np.float64)
        if sum_x is None:
            sum_x = np.zeros(features.shape[1], dtype=np.float64)
            sum_x2 = np.zeros(features.shape[1], dtype=np.float64)
        count += features.shape[0]
        sum_x += features.sum(axis=0)
        sum_x2 += (features * features).sum(axis=0)

    if count == 0 or sum_x is None or sum_x2 is None:
        raise ValueError("Cannot fit feature normalizer on an empty training split")
    mean = sum_x / count
    var = np.maximum(sum_x2 / count - mean * mean, 1.0e-12)
    return FeatureNormalizer(enabled=True, x_mean=mean.tolist(), x_std=np.sqrt(var).tolist())


class SourceFileDataset(Dataset):
    def __init__(
        self,
        files: list[Path],
        cfg: AcousticConfig,
        normalizer: Normalizer,
        feature_normalizer: FeatureNormalizer | None = None,
    ):
        self.files = files
        self.cfg = cfg
        self.normalizer = normalizer
        self.feature_normalizer = feature_normalizer or FeatureNormalizer(enabled=False)
        self.layer_weights = parse_layer_weights(cfg.layer_weights)
        self.exclude_layers = parse_layer_names(cfg.exclude_layers)

    def __len__(self) -> int:
        return len(self.files)

    def _sample_weights(self, raw: torch.Tensor, point_index: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        weights = torch.where(
            point_index <= 9,
            torch.full_like(y[:, 0], float(self.cfg.target_sensor_weight)),
            torch.ones_like(y[:, 0]),
        )
        if not self.layer_weights:
            return weights

        material_id = point_material_id(raw[:, 0], raw[:, 1], self.cfg)
        masks = {
            "target9": point_index <= 9,
            "air_or_outside": (material_id == 0) & (point_index > 9),
            "skin": (material_id == 1) & (point_index > 9),
            "fat": (material_id == 2) & (point_index > 9),
            "muscle": (material_id == 3) & (point_index > 9),
            "cavity": (material_id == 4) & (point_index > 9),
            "far_field": (point_index <= 9) | (material_id == 0),
        }
        for layer, value in self.layer_weights.items():
            weights = torch.where(masks[layer], torch.full_like(weights, value), weights)
        return weights

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.files[index]
        raw_rows = []
        target_rows = []
        point_rows = []
        try:
            for row in iter_clean_csv_rows(path):
                if self.exclude_layers and row_layer(row, self.cfg) in self.exclude_layers:
                    continue
                raw_rows.append([float(row[col]) for col in RAW_COLUMNS])
                target_rows.append([float(row[col]) for col in TARGET_COLUMNS])
                point_rows.append(int(row["point_index"]))
        except KeyError as exc:
            raise KeyError(f"Missing column {exc} while reading {path}") from exc
        if not raw_rows:
            raise ValueError(f"No rows left after applying exclude_layers={self.cfg.exclude_layers!r} to {path}")
        raw = torch.tensor(np.asarray(raw_rows, dtype=np.float32), dtype=torch.float32)
        y = torch.tensor(np.asarray(target_rows, dtype=np.float32), dtype=torch.float32)
        point_index = torch.tensor(np.asarray(point_rows, dtype=np.int64), dtype=torch.long)
        sensor_weight = self._sample_weights(raw, point_index, y)
        return {
            "raw": raw,
            "features": self.feature_normalizer.encode_x(layered_path_features(raw, self.cfg)),
            "target": self.normalizer.encode_y(y),
            "target_physical": y,
            "weight": sensor_weight,
            "point_index": point_index,
            "source_id": torch.tensor(source_id_from_path(path), dtype=torch.long),
        }


def collate_source_batches(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key in items[0]:
        if key == "source_id":
            out[key] = torch.stack([item[key] for item in items])
        else:
            out[key] = torch.cat([item[key] for item in items], dim=0)
    return out
