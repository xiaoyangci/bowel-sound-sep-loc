from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from tqdm import tqdm

WORK_ROOT = Path(__file__).resolve().parents[1]
SEP_LOC_ROOT = WORK_ROOT / "sep_loc"
MLP_ROOT = WORK_ROOT / "mlp"
if SEP_LOC_ROOT.exists():
    sys.path.insert(0, str(SEP_LOC_ROOT))
if MLP_ROOT.exists():
    sys.path.insert(0, str(MLP_ROOT))

from separation_localization.simulation import (
    propagate_source,
    read_time_signal,
    read_transfer_function,
    write_metadata,
)
from mlp_transfer import MlpTransferPredictor


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_LIBRARY_10K = PROJECT_ROOT / "config" / "source_library_base254_support_10k.csv"
DEFAULT_SIGNAL_DIR = PROJECT_ROOT / "data" / "source_signals_literature_mixed_0p4s_500"
DEFAULT_SOURCE_POINTS = DEFAULT_SOURCE_LIBRARY_10K
DEFAULT_MLP_TEMPLATE = MLP_ROOT / "data" / "9sensors" / "9sensors_1.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build time-domain 9-sensor mixture dataset for separation/localization.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-signal", type=Path, action="append", dest="signals")
    parser.add_argument("--source-ids", type=int, nargs="+")
    parser.add_argument("--randomize-each-sample", action="store_true", help="Randomly choose signals and source points for every generated sample.")
    parser.add_argument("--sources-per-sample", type=int, help="Number of active sources per sample in --randomize-each-sample mode.")
    parser.add_argument("--signal-dir", type=Path, default=DEFAULT_SIGNAL_DIR, help="Signal pool directory for --randomize-each-sample.")
    parser.add_argument("--source-points", type=Path, default=DEFAULT_SOURCE_POINTS, help="Source point catalog for --randomize-each-sample.")
    parser.add_argument("--transfer-source", choices=["csv", "mlp"], default="csv", help="Use precomputed CSV transfer functions or predict them with the MLP surrogate.")
    parser.add_argument("--mlp-checkpoint", type=Path, help="best.pt for --transfer-source mlp.")
    parser.add_argument("--mlp-template-csv", type=Path, default=DEFAULT_MLP_TEMPLATE, help="Template target9 CSV providing sensor coordinates and frequency grid.")
    parser.add_argument("--mlp-batch-size", type=int, default=512)
    parser.add_argument("--mlp-device", default="auto")
    parser.add_argument("--gaussian-radius-mm", type=float, default=6.0)
    parser.add_argument("--min-distance-factor", type=float, default=2.0)
    parser.add_argument("--component-cache-size", type=int, default=512, help="Max propagated signal/source pairs cached in random mode; 0 disables caching.")
    parser.add_argument("--signal-cache-size", type=int, default=64, help="Max source signals cached in random mode; 0 disables caching.")
    parser.add_argument("--transfer-cache-size", type=int, default=64, help="Max transfer functions cached in random mode; 0 disables caching.")
    parser.add_argument("--n-train", type=int, default=800)
    parser.add_argument("--n-val", type=int, default=120)
    parser.add_argument("--n-test", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument(
        "--window-duration-ms",
        type=float,
        help="Output acquisition window length in ms. Defaults to the source signal length.",
    )
    parser.add_argument("--max-delay-ms", type=float, default=60.0)
    parser.add_argument("--gain-low", type=float, default=0.7)
    parser.add_argument("--gain-high", type=float, default=1.3)
    return parser.parse_args()


def read_source_points(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        sample = handle.readline()
        handle.seek(0)
        has_header = any(name in sample for name in ("source_id", "xs_mm", "ys_mm", "zs_mm"))
        if has_header:
            rows = list(csv.DictReader(handle))
            for idx, row in enumerate(rows, start=1):
                row["source_id"] = int(row.get("source_id") or idx)
                row["xs_mm"] = float(row["xs_mm"])
                row["ys_mm"] = float(row["ys_mm"])
                row["zs_mm"] = float(row["zs_mm"])
            return rows

        rows = []
        reader = csv.reader(handle)
        for idx, row in enumerate(reader, start=1):
            if not row:
                continue
            xs, ys, zs = [float(value) for value in row[:3]]
            rows.append({
                "source_id": idx,
                "xs_mm": xs,
                "ys_mm": ys,
                "zs_mm": zs,
            })
        return rows


def list_signal_csvs(path: Path) -> list[Path]:
    signal_paths = []
    for candidate in sorted(path.glob("*.csv")):
        try:
            with candidate.open(newline="", encoding="utf-8-sig") as handle:
                header = handle.readline()
        except OSError:
            continue
        if "time_s" in header:
            signal_paths.append(candidate)
    return signal_paths


def distance_mm(a: dict, b: dict) -> float:
    return math.sqrt((a["xs_mm"] - b["xs_mm"]) ** 2 + (a["ys_mm"] - b["ys_mm"]) ** 2 + (a["zs_mm"] - b["zs_mm"]) ** 2)


def choose_non_overlapping_points(
    points: list[dict],
    n: int,
    min_distance_mm: float,
    rng: np.random.Generator,
    point_weights: np.ndarray | None = None,
    max_draws: int = 10000,
) -> list[dict]:
    if n > len(points):
        raise ValueError(f"Requested {n} source points, but only {len(points)} are available")
    chosen: list[dict] = []
    used_ids: set[int] = set()
    draws = 0
    while len(chosen) < n and draws < max_draws:
        draws += 1
        if point_weights is None:
            candidate = points[int(rng.integers(0, len(points)))]
        else:
            candidate = points[int(rng.choice(len(points), p=point_weights))]
        if candidate["source_id"] in used_ids:
            continue
        if any(distance_mm(candidate, other) < min_distance_mm for other in chosen):
            continue
        chosen.append(candidate)
        used_ids.add(candidate["source_id"])
    if len(chosen) != n:
        raise RuntimeError(f"Could not choose {n} points with min_distance_mm={min_distance_mm}")
    return chosen


def resolve_assignments(args: argparse.Namespace) -> tuple[list[Path], list[int], str | None]:
    if args.randomize_each_sample:
        forbidden = []
        if args.signals:
            forbidden.append("--source-signal")
        if args.source_ids:
            forbidden.append("--source-ids")
        if forbidden:
            raise ValueError(f"--randomize-each-sample cannot be combined with {', '.join(forbidden)}")
        if not args.sources_per_sample or args.sources_per_sample <= 0:
            raise ValueError("--randomize-each-sample requires --sources-per-sample > 0")
        return [], [], None

    if not args.signals or not args.source_ids:
        raise ValueError(
            "Manual fixed-source mode now requires explicit --source-signal and --source-ids. "
            "The recommended route is --randomize-each-sample with the mixed signal library and 10k source points."
        )
    signals = args.signals
    source_ids = args.source_ids
    if len(signals) != len(source_ids):
        raise ValueError(
            "The number of source signals must match source ids. "
            "Repeat --source-signal once per id, or use the recommended --randomize-each-sample mode."
        )
    return signals, source_ids, None


def output_n_samples(source_n_samples: int, fs_hz: float, window_duration_ms: float | None) -> int:
    if window_duration_ms is None:
        return source_n_samples
    if window_duration_ms <= 0:
        raise ValueError(f"--window-duration-ms must be positive, got {window_duration_ms}")
    n_samples = int(round(window_duration_ms * 1.0e-3 * fs_hz))
    if n_samples < source_n_samples:
        raise ValueError(
            f"--window-duration-ms={window_duration_ms:g} ms gives {n_samples} samples, "
            f"shorter than source signal length {source_n_samples} samples."
        )
    return n_samples


def place_signal(signal: np.ndarray, delay_samples: int, n_samples: int) -> np.ndarray:
    out = np.zeros(n_samples, dtype=signal.dtype)
    if delay_samples >= n_samples:
        return out
    copy_len = min(len(signal), n_samples - delay_samples)
    if copy_len > 0:
        out[delay_samples:delay_samples + copy_len] = signal[:copy_len]
    return out


def place_component(component: np.ndarray, delay_samples: int, n_samples: int) -> np.ndarray:
    return np.stack([place_signal(channel, delay_samples, n_samples) for channel in component], axis=0)


def plan_source_timing(
    n_sources: int,
    fs_hz: float,
    max_delay_ms: float,
    gain_low: float,
    gain_high: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    max_shift = int(round(max_delay_ms * 1.0e-3 * fs_hz))
    delays = rng.integers(0, max_shift + 1, size=n_sources, dtype=np.int64)
    gains = rng.uniform(gain_low, gain_high, size=n_sources).astype(np.float32)
    return delays, gains


def make_sample(
    base_components: list[np.ndarray],
    dry_values: list[np.ndarray],
    coords_mm: np.ndarray,
    fs_hz: float,
    n_samples: int,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> dict:
    shifted = []
    dry_shifted = []
    delays, gains = plan_source_timing(
        len(base_components),
        fs_hz,
        args.max_delay_ms,
        args.gain_low,
        args.gain_high,
        rng,
    )
    for component, dry_value, delay, gain in zip(base_components, dry_values, delays, gains):
        delay = int(delay)
        gain = float(gain)
        shifted.append(gain * place_component(component, delay, n_samples))
        dry_shifted.append(gain * place_signal(dry_value, delay, n_samples))
    sources = np.stack(shifted, axis=0).astype(np.float32)
    dry_sources = np.stack(dry_shifted, axis=0).astype(np.float32)
    mixture = sources.sum(axis=0)
    rms = np.sqrt(np.mean(mixture ** 2) + 1.0e-12)
    noise = rng.normal(0.0, args.noise_std * rms, size=mixture.shape).astype(np.float32)
    mixture = mixture + noise
    scale = np.sqrt(np.mean(mixture ** 2) + 1.0e-12).astype(np.float32)
    return {
        "mixture": (mixture / scale).astype(np.float32),
        "sources": (sources / scale).astype(np.float32),
        "dry_sources": dry_sources.astype(np.float32),
        "coords_mm": coords_mm.astype(np.float32),
        "delays": delays.astype(np.int64),
        "gains": gains.astype(np.float32),
        "scale": np.asarray(scale, dtype=np.float32),
    }


class ComponentCache:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self.items: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    def get(self, key: tuple[int, int]) -> np.ndarray | None:
        value = self.items.get(key)
        if value is not None:
            self.items.move_to_end(key)
        return value

    def put(self, key: tuple[int, int], value: np.ndarray) -> None:
        if self.max_size <= 0:
            return
        self.items[key] = value
        self.items.move_to_end(key)
        while len(self.items) > self.max_size:
            self.items.popitem(last=False)


class SignalCache:
    def __init__(self, paths: list[Path], fs_hz: float, n_samples: int, max_size: int):
        self.paths = paths
        self.fs_hz = fs_hz
        self.n_samples = n_samples
        self.max_size = max_size
        self.items: OrderedDict[int, np.ndarray] = OrderedDict()

    def get(self, signal_index: int) -> np.ndarray:
        value = self.items.get(signal_index)
        if value is not None:
            self.items.move_to_end(signal_index)
            return value

        loaded = read_time_signal(self.paths[signal_index])
        if round(loaded.fs_hz, 6) != round(self.fs_hz, 6):
            raise ValueError(f"Signal sampling rate mismatch for {self.paths[signal_index]}: {loaded.fs_hz} vs {self.fs_hz}")
        if len(loaded.value) < self.n_samples:
            raise ValueError(f"Signal {self.paths[signal_index]} has {len(loaded.value)} samples, expected at least {self.n_samples}")
        value = loaded.value[:self.n_samples]
        if self.max_size > 0:
            self.items[signal_index] = value
            self.items.move_to_end(signal_index)
            while len(self.items) > self.max_size:
                self.items.popitem(last=False)
        return value


class TransferFunctionCache:
    def __init__(
        self,
        max_size: int,
        transfer_source: str = "csv",
        predictor: MlpTransferPredictor | None = None,
    ):
        self.max_size = max_size
        self.items: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self.freq_min_seen: list[float] = []
        self.freq_max_seen: list[float] = []
        self.transfer_source = transfer_source
        self.predictor = predictor

    def get(self, point: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        source_id = int(point["source_id"])
        value = self.items.get(source_id)
        if value is not None:
            self.items.move_to_end(source_id)
            return value

        if self.transfer_source == "mlp":
            if self.predictor is None:
                raise ValueError("transfer_source='mlp' requires an MlpTransferPredictor")
            freqs, h, coord = self.predictor.predict(float(point["xs_mm"]), float(point["ys_mm"]), float(point["zs_mm"]))
        else:
            tf_path = MLP_ROOT / "data" / "9sensors" / f"9sensors_{source_id}.csv"
            if not tf_path.exists():
                raise FileNotFoundError(tf_path)
            freqs, h, coord = read_transfer_function(tf_path)
        value = (freqs, h, coord)
        self.freq_min_seen.append(float(freqs.min()))
        self.freq_max_seen.append(float(freqs.max()))
        if self.max_size > 0:
            self.items[source_id] = value
            self.items.move_to_end(source_id)
            while len(self.items) > self.max_size:
                self.items.popitem(last=False)
        return value


def get_component(
    signal_index: int,
    point: dict,
    signal_cache: SignalCache,
    fs_hz: float,
    transfer_cache: TransferFunctionCache,
    component_cache: ComponentCache,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    source_id = int(point["source_id"])
    key = (signal_index, source_id)
    component = component_cache.get(key)
    freqs, h, coord = transfer_cache.get(point)
    if component is None:
        component = propagate_source(signal_cache.get(signal_index), fs_hz, freqs, h)
        component_cache.put(key, component)
    return component, coord, float(freqs.min()), float(freqs.max())


def make_random_sample(
    signal_cache: SignalCache,
    signal_paths: list[Path],
    points: list[dict],
    fs_hz: float,
    n_samples: int,
    transfer_cache: TransferFunctionCache,
    component_cache: ComponentCache,
    args: argparse.Namespace,
    rng: np.random.Generator,
    point_weights: np.ndarray | None = None,
) -> dict:
    min_distance = args.gaussian_radius_mm * args.min_distance_factor
    chosen_points = choose_non_overlapping_points(points, args.sources_per_sample, min_distance, rng, point_weights=point_weights)
    signal_indices = rng.choice(len(signal_paths), size=args.sources_per_sample, replace=False)
    base_components = []
    dry_values = []
    coords = []
    source_ids = []
    selected_signal_files = []
    tf_freq_min = []
    tf_freq_max = []
    for signal_index, point in zip(signal_indices, chosen_points):
        source_id = int(point["source_id"])
        component, coord, f_min, f_max = get_component(int(signal_index), point, signal_cache, fs_hz, transfer_cache, component_cache)
        base_components.append(component)
        dry_values.append(signal_cache.get(int(signal_index)))
        coords.append(coord)
        source_ids.append(source_id)
        selected_signal_files.append(str(signal_paths[int(signal_index)]))
        tf_freq_min.append(f_min)
        tf_freq_max.append(f_max)
    sample = make_sample(base_components, dry_values, np.stack(coords, axis=0), fs_hz, n_samples, args, rng)
    sample["source_ids"] = np.asarray(source_ids, dtype=np.int64)
    sample["signal_indices"] = np.asarray(signal_indices, dtype=np.int64)
    sample["tf_freq_min_hz"] = np.asarray(min(tf_freq_min), dtype=np.float32)
    sample["tf_freq_max_hz"] = np.asarray(max(tf_freq_max), dtype=np.float32)
    return sample


def main() -> None:
    args = parse_args()
    signals, source_ids, match_csv = resolve_assignments(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    if args.transfer_source == "mlp" and args.mlp_checkpoint is None:
        raise ValueError("--transfer-source mlp requires --mlp-checkpoint")
    mlp_predictor = (
        MlpTransferPredictor(
            args.mlp_checkpoint,
            args.mlp_template_csv,
            batch_size=args.mlp_batch_size,
            device=args.mlp_device,
        )
        if args.transfer_source == "mlp"
        else None
    )

    if args.randomize_each_sample:
        signal_paths = list_signal_csvs(args.signal_dir)
        if len(signal_paths) < args.sources_per_sample:
            raise ValueError(f"Need at least {args.sources_per_sample} signal CSVs under {args.signal_dir}, found {len(signal_paths)}")
        points = read_source_points(args.source_points)
        if len(points) < args.sources_per_sample:
            raise ValueError(f"Need at least {args.sources_per_sample} source points in {args.source_points}, found {len(points)}")
        print(
            f"[build] output={args.output_dir} mode=random_each_sample sources_per_sample={args.sources_per_sample} "
            f"signal_pool={len(signal_paths)} source_point_pool={len(points)} "
            f"n_train={args.n_train} n_val={args.n_val} n_test={args.n_test} "
            f"signal_cache={args.signal_cache_size} transfer_cache={args.transfer_cache_size} component_cache={args.component_cache_size}",
            flush=True,
        )
        first_signal = read_time_signal(signal_paths[0])
        fs_hz = first_signal.fs_hz
        source_n_samples = len(first_signal.value)
        n_samples = output_n_samples(source_n_samples, fs_hz, args.window_duration_ms)
        signal_cache = SignalCache(signal_paths, fs_hz, source_n_samples, args.signal_cache_size)
        transfer_cache = TransferFunctionCache(args.transfer_cache_size, args.transfer_source, mlp_predictor)
        component_cache = ComponentCache(args.component_cache_size)
        split_counts = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
        index = 0
        for split, count in split_counts.items():
            split_dir = args.output_dir / split
            split_dir.mkdir(parents=True, exist_ok=True)
            bar = tqdm(range(count), desc=f"build {split}", unit="sample", dynamic_ncols=True, ascii=True)
            for _ in bar:
                sample = make_random_sample(
                    signal_cache,
                    signal_paths,
                    points,
                    fs_hz,
                    n_samples,
                    transfer_cache,
                    component_cache,
                    args,
                    rng,
                )
                np.savez_compressed(split_dir / f"sample_{index:06d}.npz", **sample)
                index += 1
                bar.set_postfix(
                    sig_cache=len(signal_cache.items),
                    tf_cache=len(transfer_cache.items),
                    comp_cache=len(component_cache.items),
                )

        write_metadata(args.output_dir / "metadata.json", {
            "mode": "random_each_sample",
            "signal_dir": str(args.signal_dir),
            "source_points": str(args.source_points),
            "source_signal_files": [str(path) for path in signal_paths],
            "source_point_ids": [int(point["source_id"]) for point in points],
            "n_sources": args.sources_per_sample,
            "sources_per_sample": args.sources_per_sample,
            "has_dry_sources": True,
            "fs_hz": fs_hz,
            "n_samples": n_samples,
            "duration_s": n_samples / fs_hz,
            "source_n_samples": source_n_samples,
            "source_duration_s": source_n_samples / fs_hz,
            "window_duration_ms": args.window_duration_ms,
            "transfer_frequency_min_hz": min(transfer_cache.freq_min_seen) if transfer_cache.freq_min_seen else None,
            "transfer_frequency_max_hz": max(transfer_cache.freq_max_seen) if transfer_cache.freq_max_seen else None,
            "transfer_source": args.transfer_source,
            "mlp_checkpoint": str(args.mlp_checkpoint) if args.mlp_checkpoint else None,
            "mlp_template_csv": str(args.mlp_template_csv) if args.transfer_source == "mlp" else None,
            "n_train": args.n_train,
            "n_val": args.n_val,
            "n_test": args.n_test,
            "noise_std": args.noise_std,
            "max_delay_ms": args.max_delay_ms,
            "gain_low": args.gain_low,
            "gain_high": args.gain_high,
            "gaussian_radius_mm": args.gaussian_radius_mm,
            "min_distance_factor": args.min_distance_factor,
            "component_cache_size": args.component_cache_size,
            "signal_cache_size": args.signal_cache_size,
            "transfer_cache_size": args.transfer_cache_size,
        })
        return

    print(
        f"[build] output={args.output_dir} n_sources={len(source_ids)} "
        f"n_train={args.n_train} n_val={args.n_val} n_test={args.n_test} match_csv={match_csv}",
        flush=True,
    )
    for slot, (signal, source_id) in enumerate(zip(signals, source_ids)):
        print(f"[build] slot={slot} source_id={source_id} signal={signal}", flush=True)
    loaded = [read_time_signal(path) for path in signals]
    fs_values = {round(item.fs_hz, 6) for item in loaded}
    if len(fs_values) != 1:
        raise ValueError(f"All source signals must share the same sampling rate, got {fs_values}")
    fs_hz = loaded[0].fs_hz
    source_n_samples = min(len(item.value) for item in loaded)
    n_samples = output_n_samples(source_n_samples, fs_hz, args.window_duration_ms)
    source_values = [item.value[:source_n_samples] for item in loaded]

    base_components = []
    coords = []
    tf_freq_min = []
    tf_freq_max = []
    fixed_point_lookup = {int(point["source_id"]): point for point in read_source_points(args.source_points)}
    fixed_transfer_cache = TransferFunctionCache(args.transfer_cache_size, args.transfer_source, mlp_predictor)
    for source_id, signal in zip(source_ids, source_values):
        if args.transfer_source == "mlp":
            if int(source_id) not in fixed_point_lookup:
                raise ValueError(f"source_id={source_id} was not found in --source-points for MLP transfer prediction")
            freqs, h, coord = fixed_transfer_cache.get(fixed_point_lookup[int(source_id)])
        else:
            tf_path = MLP_ROOT / "data" / "9sensors" / f"9sensors_{source_id}.csv"
            if not tf_path.exists():
                raise FileNotFoundError(tf_path)
            freqs, h, coord = read_transfer_function(tf_path)
        base_components.append(propagate_source(signal, fs_hz, freqs, h))
        coords.append(coord)
        tf_freq_min.append(float(freqs.min()))
        tf_freq_max.append(float(freqs.max()))
    coords_mm = np.stack(coords, axis=0)

    split_counts = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    index = 0
    for split, count in split_counts.items():
        split_dir = args.output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for _ in tqdm(range(count), desc=f"build {split}", unit="sample"):
            sample = make_sample(base_components, source_values, coords_mm, fs_hz, n_samples, args, rng)
            np.savez_compressed(split_dir / f"sample_{index:06d}.npz", **sample)
            index += 1

    write_metadata(args.output_dir / "metadata.json", {
        "source_signal_files": [str(path) for path in signals],
        "source_ids": source_ids,
        "n_sources": len(source_ids),
        "has_dry_sources": True,
        "match_csv": match_csv,
        "coords_mm": coords_mm.tolist(),
        "fs_hz": fs_hz,
        "n_samples": n_samples,
        "duration_s": n_samples / fs_hz,
        "source_n_samples": source_n_samples,
        "source_duration_s": source_n_samples / fs_hz,
        "window_duration_ms": args.window_duration_ms,
        "transfer_frequency_min_hz": min(tf_freq_min),
        "transfer_frequency_max_hz": max(tf_freq_max),
        "transfer_source": args.transfer_source,
        "mlp_checkpoint": str(args.mlp_checkpoint) if args.mlp_checkpoint else None,
        "mlp_template_csv": str(args.mlp_template_csv) if args.transfer_source == "mlp" else None,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "noise_std": args.noise_std,
        "max_delay_ms": args.max_delay_ms,
        "gain_low": args.gain_low,
        "gain_high": args.gain_high,
    })


if __name__ == "__main__":
    main()


