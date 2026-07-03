from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze separation/localization prediction errors.")
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coord-good-mm", type=float, default=20.0)
    parser.add_argument("--dry-good-db", type=float, default=10.0)
    parser.add_argument("--dry-bad-db", type=float, default=0.0)
    parser.add_argument("--n-worst", type=int, default=50)
    parser.add_argument("--bins", type=int, default=5, help="Number of equal-width bins per coordinate axis.")
    return parser.parse_args()


def _read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            parsed = dict(row)
            for key in (
                "sample_index",
                "source_slot",
                "matched_pred_slot",
                "true_x_mm",
                "true_y_mm",
                "true_z_mm",
                "pred_x_mm",
                "pred_y_mm",
                "pred_z_mm",
                "coord_error_mm",
                "gaussian_score",
                "separation_mse",
                "si_sdr_db_mean9",
                "dry_mse",
                "dry_si_sdr_db",
            ):
                if key in parsed and parsed[key] != "":
                    parsed[key] = int(float(parsed[key])) if key.endswith("index") or key.endswith("slot") else float(parsed[key])
            rows.append(parsed)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
    }


def _corr(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if float(aa.std()) == 0.0 or float(bb.std()) == 0.0:
        return None
    return float(np.corrcoef(aa, bb)[0, 1])


def _dist(a: dict, b: dict) -> float:
    dx = a["true_x_mm"] - b["true_x_mm"]
    dy = a["true_y_mm"] - b["true_y_mm"]
    dz = a["true_z_mm"] - b["true_z_mm"]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _axis_bins(values: list[float], bins: int) -> np.ndarray:
    lo = float(min(values))
    hi = float(max(values))
    if lo == hi:
        return np.asarray([lo, hi + 1.0], dtype=np.float64)
    return np.linspace(lo, hi, bins + 1)


def _bin_label(value: float, edges: np.ndarray) -> str:
    idx = int(np.searchsorted(edges, value, side="right") - 1)
    idx = max(0, min(idx, len(edges) - 2))
    return f"{edges[idx]:.1f}..{edges[idx + 1]:.1f}"


def _group_stats(rows: list[dict], key: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    out = []
    for value, items in groups.items():
        coord = _summary([float(row["coord_error_mm"]) for row in items])
        dry = _summary([float(row["dry_si_sdr_db"]) for row in items if "dry_si_sdr_db" in row])
        out.append({
            key: value,
            "n_source_instances": coord["n"],
            "coord_error_mean_mm": coord["mean"],
            "coord_error_median_mm": coord["median"],
            "coord_error_p90_mm": coord["p90"],
            "coord_error_max_mm": coord["max"],
            "dry_si_sdr_mean_db": dry.get("mean"),
            "dry_si_sdr_median_db": dry.get("median"),
        })
    out.sort(key=lambda item: (-item["coord_error_mean_mm"], -item["n_source_instances"]))
    return out


def main() -> None:
    args = parse_args()
    rows = _read_rows(args.predictions_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_sample: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_sample[int(row["sample_index"])].append(row)

    sample_rows = []
    for sample_index, items in sorted(by_sample.items()):
        items = sorted(items, key=lambda row: int(row["source_slot"]))
        coord_errors = [float(row["coord_error_mm"]) for row in items]
        dry_scores = [float(row["dry_si_sdr_db"]) for row in items]
        pair_dists = [_dist(items[i], items[j]) for i in range(len(items)) for j in range(i + 1, len(items))]
        sample_rows.append({
            "sample_index": sample_index,
            "n_sources": len(items),
            "coord_mean_mm": float(np.mean(coord_errors)),
            "coord_max_mm": float(np.max(coord_errors)),
            "coord_min_mm": float(np.min(coord_errors)),
            "dry_si_sdr_mean_db": float(np.mean(dry_scores)),
            "dry_si_sdr_min_db": float(np.min(dry_scores)),
            "dry_si_sdr_max_db": float(np.max(dry_scores)),
            "min_source_distance_mm": float(np.min(pair_dists)) if pair_dists else None,
            "mean_source_distance_mm": float(np.mean(pair_dists)) if pair_dists else None,
            "all_sources_coord_good": bool(max(coord_errors) <= args.coord_good_mm),
            "all_sources_dry_good": bool(min(dry_scores) >= args.dry_good_db),
            "has_bad_dry_source": bool(min(dry_scores) < args.dry_bad_db),
        })

    for row in rows:
        row["true_coord_key"] = f"{row['true_x_mm']:.3f},{row['true_y_mm']:.3f},{row['true_z_mm']:.3f}"

    x_edges = _axis_bins([float(row["true_x_mm"]) for row in rows], args.bins)
    y_edges = _axis_bins([float(row["true_y_mm"]) for row in rows], args.bins)
    z_edges = _axis_bins([float(row["true_z_mm"]) for row in rows], args.bins)
    for row in rows:
        row["x_bin"] = _bin_label(float(row["true_x_mm"]), x_edges)
        row["y_bin"] = _bin_label(float(row["true_y_mm"]), y_edges)
        row["z_bin"] = _bin_label(float(row["true_z_mm"]), z_edges)

    source_rows = sorted(rows, key=lambda row: float(row["coord_error_mm"]), reverse=True)
    sample_worst = sorted(sample_rows, key=lambda row: float(row["coord_mean_mm"]), reverse=True)
    sample_best = sorted(sample_rows, key=lambda row: float(row["coord_mean_mm"]))

    _write_csv(args.output_dir / "sample_level_errors.csv", sample_rows)
    _write_csv(args.output_dir / "sample_level_worst.csv", sample_worst[: args.n_worst])
    _write_csv(args.output_dir / "sample_level_best.csv", sample_best[: args.n_worst])
    _write_csv(args.output_dir / "source_instance_worst.csv", source_rows[: args.n_worst])
    _write_csv(args.output_dir / "by_true_point.csv", _group_stats(rows, "true_coord_key"))
    _write_csv(args.output_dir / "by_x_bin.csv", _group_stats(rows, "x_bin"))
    _write_csv(args.output_dir / "by_y_bin.csv", _group_stats(rows, "y_bin"))
    _write_csv(args.output_dir / "by_z_bin.csv", _group_stats(rows, "z_bin"))

    coord_errors = [float(row["coord_error_mm"]) for row in rows]
    dry_scores = [float(row["dry_si_sdr_db"]) for row in rows]
    sample_coord = [float(row["coord_mean_mm"]) for row in sample_rows]
    sample_dry = [float(row["dry_si_sdr_mean_db"]) for row in sample_rows]
    min_dist = [float(row["min_source_distance_mm"]) for row in sample_rows if row["min_source_distance_mm"] is not None]
    min_dist_coord = [float(row["coord_mean_mm"]) for row in sample_rows if row["min_source_distance_mm"] is not None]

    summary = {
        "input_csv": str(args.predictions_csv),
        "n_samples": len(sample_rows),
        "n_source_instances": len(rows),
        "coord_error_mm": _summary(coord_errors),
        "dry_si_sdr_db": _summary(dry_scores),
        "sample_coord_mean_mm": _summary(sample_coord),
        "sample_coord_max_mm": _summary([float(row["coord_max_mm"]) for row in sample_rows]),
        "all_sources_coord_good_rate": float(np.mean([bool(row["all_sources_coord_good"]) for row in sample_rows])),
        "all_sources_dry_good_rate": float(np.mean([bool(row["all_sources_dry_good"]) for row in sample_rows])),
        "has_bad_dry_source_rate": float(np.mean([bool(row["has_bad_dry_source"]) for row in sample_rows])),
        "corr_source_coord_error_vs_dry_sisdr": _corr(coord_errors, dry_scores),
        "corr_sample_coord_mean_vs_dry_mean": _corr(sample_coord, sample_dry),
        "corr_sample_coord_mean_vs_min_source_distance": _corr(min_dist_coord, min_dist),
        "worst_sample_output": str(args.output_dir / "sample_level_worst.csv"),
        "worst_source_output": str(args.output_dir / "source_instance_worst.csv"),
    }
    (args.output_dir / "error_analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
