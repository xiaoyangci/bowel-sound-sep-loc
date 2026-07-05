from __future__ import annotations

import csv
import random
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .config import AcousticConfig


def iter_clean_csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {path}")
        for row in reader:
            yield {str(key).strip(): value for key, value in row.items() if key is not None}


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
