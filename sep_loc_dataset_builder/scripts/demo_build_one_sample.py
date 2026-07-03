#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = PROJECT_ROOT.parent
SEP_LOC_ROOT = WORK_ROOT / "sep_loc"
if SEP_LOC_ROOT.exists():
    sys.path.insert(0, str(SEP_LOC_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from mlp_transfer import MlpTransferPredictor, read_target9_template, write_transfer_csv
from separation_localization.simulation import propagate_source, read_time_signal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and visualize one full n-source sep-loc dataset sample.")
    parser.add_argument("--output-dir", type=Path, default=WORK_ROOT / "sep_loc" / "runs" / "dataset_build_demo_n3")
    parser.add_argument("--n-sources", type=int, default=3)
    parser.add_argument("--signal-dir", type=Path, default=PROJECT_ROOT / "data" / "source_signals_literature_mixed_0p4s_500")
    parser.add_argument("--source-points", type=Path, default=PROJECT_ROOT / "config" / "source_library_base254_support_10k.csv")
    parser.add_argument("--checkpoint", type=Path, default=WORK_ROOT / "mlp" / "runs" / "coord_decoder9_source_raw_no_cavity_lr3e4_e150" / "best.pt")
    parser.add_argument("--template-csv", type=Path, default=WORK_ROOT / "mlp" / "data" / "9sensors" / "9sensors_1.csv")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-distance-mm", type=float, default=12.0)
    parser.add_argument("--max-delay-ms", type=float, default=100.0)
    parser.add_argument("--gain-low", type=float, default=0.7)
    parser.add_argument("--gain-high", type=float, default=1.3)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--mlp-batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def read_points(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        first = handle.readline()
        handle.seek(0)
        has_header = any(name in first for name in ("source_id", "xs_mm", "ys_mm", "zs_mm"))
        if has_header:
            rows = list(csv.DictReader(handle))
            out = []
            for idx, row in enumerate(rows, start=1):
                out.append({
                    "source_id": int(row.get("source_id") or idx),
                    "xs_mm": float(row["xs_mm"]),
                    "ys_mm": float(row["ys_mm"]),
                    "zs_mm": float(row["zs_mm"]),
                })
            return out
        out = []
        for idx, row in enumerate(csv.reader(handle), start=1):
            if row:
                out.append({
                    "source_id": idx,
                    "xs_mm": float(row[0]),
                    "ys_mm": float(row[1]),
                    "zs_mm": float(row[2]),
                })
        return out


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


def distance(a: dict, b: dict) -> float:
    return math.sqrt(
        (a["xs_mm"] - b["xs_mm"]) ** 2
        + (a["ys_mm"] - b["ys_mm"]) ** 2
        + (a["zs_mm"] - b["zs_mm"]) ** 2
    )


def choose_points(points: list[dict], n: int, min_distance_mm: float, rng: np.random.Generator) -> list[dict]:
    chosen: list[dict] = []
    used: set[int] = set()
    for _ in range(20000):
        if len(chosen) == n:
            return chosen
        point = points[int(rng.integers(0, len(points)))]
        if point["source_id"] in used:
            continue
        if any(distance(point, old) < min_distance_mm for old in chosen):
            continue
        chosen.append(point)
        used.add(point["source_id"])
    raise RuntimeError(f"Could not choose {n} source points with min_distance_mm={min_distance_mm}")


def place_signal(signal: np.ndarray, delay_samples: int, n_samples: int) -> np.ndarray:
    out = np.zeros(n_samples, dtype=np.float32)
    end = min(n_samples, delay_samples + len(signal))
    if end > delay_samples:
        out[delay_samples:end] = signal[: end - delay_samples]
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


def write_selection_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_waveforms(
    path: Path,
    signals: list[np.ndarray],
    fs_hz: float,
    labels: list[str],
    delays: np.ndarray | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_ms = np.arange(len(signals[0]), dtype=np.float32) / fs_hz * 1000.0
    fig, axes = plt.subplots(len(signals) + 1, 1, figsize=(12, 2.1 * (len(signals) + 1)), sharex=True, dpi=160)
    for idx, signal in enumerate(signals):
        axes[idx].plot(t_ms, signal, linewidth=1.0)
        if delays is not None:
            delay_ms = float(delays[idx]) / fs_hz * 1000.0
            axes[idx].axvline(delay_ms, color="tab:red", linestyle="--", linewidth=0.9, alpha=0.8)
        axes[idx].set_ylabel(f"S{idx}")
        axes[idx].set_title(labels[idx], fontsize=10)
        axes[idx].grid(True, alpha=0.25)
    for idx, signal in enumerate(signals):
        axes[-1].plot(t_ms, signal, linewidth=0.9, label=f"S{idx}")
        if delays is not None:
            delay_ms = float(delays[idx]) / fs_hz * 1000.0
            axes[-1].axvline(delay_ms, linestyle="--", linewidth=0.7, alpha=0.45)
    axes[-1].set_title("Dry source waveforms overlaid")
    axes[-1].set_xlabel("Time (ms)")
    axes[-1].grid(True, alpha=0.25)
    axes[-1].legend(loc="upper right")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_positions(path: Path, points: list[dict], template_csv: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    template = read_target9_template(template_csv)
    sensor_xyz = np.asarray([
        [float(row["x_mm"]), float(row["y_mm"]), float(row["z_mm"])]
        for row in template.sensor_rows
    ])
    src_xyz = np.asarray([[p["xs_mm"], p["ys_mm"], p["zs_mm"]] for p in points], dtype=np.float32)
    fig = plt.figure(figsize=(8, 7), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(sensor_xyz[:, 0], sensor_xyz[:, 1], sensor_xyz[:, 2], c="black", s=42, label="9 sensors")
    ax.scatter(src_xyz[:, 0], src_xyz[:, 1], src_xyz[:, 2], c=["tab:blue", "tab:orange", "tab:green"][: len(points)], s=70, label="selected sources")
    for idx, p in enumerate(points):
        ax.text(p["xs_mm"], p["ys_mm"], p["zs_mm"], f"src{idx}\nrow{p['source_id']}", fontsize=8)
    ax.set_xlabel("x mm")
    ax.set_ylabel("y mm")
    ax.set_zlabel("z mm")
    ax.set_title("Selected source positions and 9 sensor points")
    ax.legend(loc="upper left")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_transfer_summary(path: Path, transfers: list[tuple[np.ndarray, np.ndarray]], labels: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(transfers)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.0 * n), dpi=160)
    if n == 1:
        axes = axes[None, :]
    for idx, (freqs, h) in enumerate(transfers):
        amp = np.abs(h)
        phase = np.angle(h)
        for sensor_idx in range(h.shape[0]):
            axes[idx, 0].plot(freqs, amp[sensor_idx], linewidth=0.65, alpha=0.85)
            axes[idx, 1].plot(freqs, phase[sensor_idx], linewidth=0.65, alpha=0.85)
        axes[idx, 0].set_title(f"{labels[idx]} amplitude |H(f)|")
        axes[idx, 1].set_title(f"{labels[idx]} phase angle(H)")
        axes[idx, 0].set_ylabel("Amplitude")
        axes[idx, 1].set_ylabel("Phase rad")
        axes[idx, 0].grid(True, alpha=0.25)
        axes[idx, 1].grid(True, alpha=0.25)
    axes[-1, 0].set_xlabel("Frequency (Hz)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_signals(path: Path, mixture: np.ndarray, sources: np.ndarray, fs_hz: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_ms = np.arange(mixture.shape[-1], dtype=np.float32) / fs_hz * 1000.0
    fig, axes = plt.subplots(10, 1, figsize=(13, 18), sharex=True, dpi=160)
    rms = np.sqrt(np.mean(mixture ** 2, axis=0))
    axes[0].plot(t_ms, rms, color="tab:red", linewidth=0.9)
    axes[0].set_title("9-sensor mixture RMS")
    axes[0].set_ylabel("RMS")
    axes[0].grid(True, alpha=0.25)
    limit = max(float(np.max(np.abs(mixture))), 1.0e-9)
    for sensor_idx in range(9):
        ax = axes[sensor_idx + 1]
        ax.plot(t_ms, mixture[sensor_idx], color="black", linewidth=0.75, label="mixture")
        for src_idx in range(sources.shape[0]):
            ax.plot(t_ms, sources[src_idx, sensor_idx], linewidth=0.55, alpha=0.65, label=f"src{src_idx}" if sensor_idx == 0 else None)
        ax.set_ylim(-1.05 * limit, 1.05 * limit)
        ax.set_ylabel(f"sen{sensor_idx + 1}")
        ax.grid(True, alpha=0.2)
        if sensor_idx == 0:
            ax.legend(loc="upper right", ncol=4)
    axes[-1].set_xlabel("Time (ms)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    signal_paths = list_signal_csvs(args.signal_dir)
    if len(signal_paths) < args.n_sources:
        raise ValueError(f"Need at least {args.n_sources} signal CSVs under {args.signal_dir}")
    points = read_points(args.source_points)
    chosen_signal_indices = rng.choice(len(signal_paths), size=args.n_sources, replace=False)
    chosen_signals = [read_time_signal(signal_paths[int(idx)]) for idx in chosen_signal_indices]
    fs_hz = float(chosen_signals[0].fs_hz)
    if any(round(item.fs_hz, 6) != round(fs_hz, 6) for item in chosen_signals):
        raise ValueError("Selected signals have different sampling rates")
    dry_values = [item.value.astype(np.float32) for item in chosen_signals]
    chosen_points = choose_points(points, args.n_sources, args.min_distance_mm, rng)
    n_samples = max(len(value) for value in dry_values) + int(round(args.max_delay_ms * 1.0e-3 * fs_hz))
    planned_delays, planned_gains = plan_source_timing(
        args.n_sources,
        fs_hz,
        args.max_delay_ms,
        args.gain_low,
        args.gain_high,
        rng,
    )
    planned_dry_values = [
        float(gain) * place_signal(dry, int(delay), n_samples)
        for dry, delay, gain in zip(dry_values, planned_delays, planned_gains)
    ]

    selection_rows = []
    for slot, (signal_idx, point, delay, gain) in enumerate(zip(chosen_signal_indices, chosen_points, planned_delays, planned_gains)):
        selection_rows.append({
            "slot": slot,
            "source_row_or_id": int(point["source_id"]),
            "xs_mm": float(point["xs_mm"]),
            "ys_mm": float(point["ys_mm"]),
            "zs_mm": float(point["zs_mm"]),
            "signal_index": int(signal_idx),
            "signal_csv": str(signal_paths[int(signal_idx)]),
            "delay_samples": int(delay),
            "delay_ms": float(delay) / fs_hz * 1000.0,
            "gain": float(gain),
        })
    write_selection_csv(args.output_dir / "00_selected_sources.csv", selection_rows)
    labels = [
        (
            f"src{row['slot']}: row/id={row['source_row_or_id']}, "
            f"delay={row['delay_ms']:.1f} ms, gain={row['gain']:.2f}, "
            f"signal={Path(row['signal_csv']).name}"
        )
        for row in selection_rows
    ]
    plot_waveforms(args.output_dir / "01_original_waveforms.png", planned_dry_values, fs_hz, labels, planned_delays)
    plot_positions(args.output_dir / "02_selected_positions.png", chosen_points, args.template_csv)

    predictor = MlpTransferPredictor(args.checkpoint, args.template_csv, batch_size=args.mlp_batch_size, device=args.device)
    transfers = []
    coords = []
    transfer_dir = args.output_dir / "predicted_transfers"
    transfer_dir.mkdir(parents=True, exist_ok=True)
    for slot, point in enumerate(chosen_points):
        freqs, h, coord = predictor.predict(float(point["xs_mm"]), float(point["ys_mm"]), float(point["zs_mm"]))
        transfers.append((freqs, h))
        coords.append(coord)
        write_transfer_csv(transfer_dir / f"source_{slot}_predicted_9sensors.csv", freqs, h, coord, args.template_csv)
        np.savez_compressed(transfer_dir / f"source_{slot}_predicted_transfer.npz", freqs=freqs, h=h, coord_mm=coord)
    plot_transfer_summary(args.output_dir / "03_predicted_transfer_functions.png", transfers, [f"src{idx}" for idx in range(args.n_sources)])

    propagated = []
    dry_shifted = []
    for dry, (freqs, h), delay, gain in zip(dry_values, transfers, planned_delays, planned_gains):
        component = propagate_source(dry, fs_hz, freqs, h)
        delay = int(delay)
        gain = float(gain)
        propagated.append(gain * place_component(component, delay, n_samples))
        dry_shifted.append(gain * place_signal(dry, delay, n_samples))
    sources = np.stack(propagated, axis=0).astype(np.float32)
    dry_sources = np.stack(dry_shifted, axis=0).astype(np.float32)
    clean_mixture = sources.sum(axis=0)
    rms = float(np.sqrt(np.mean(clean_mixture ** 2) + 1.0e-12))
    noise = rng.normal(0.0, args.noise_std * rms, size=clean_mixture.shape).astype(np.float32)
    mixture = clean_mixture + noise
    scale = np.asarray(np.sqrt(np.mean(mixture ** 2) + 1.0e-12), dtype=np.float32)
    mixture_norm = (mixture / scale).astype(np.float32)
    sources_norm = (sources / scale).astype(np.float32)
    plot_sensor_signals(args.output_dir / "04_9sensor_mixture.png", mixture_norm, sources_norm, fs_hz)

    np.savez_compressed(
        args.output_dir / "05_demo_sample.npz",
        mixture=mixture_norm,
        sources=sources_norm,
        dry_sources=dry_sources,
        coords_mm=np.stack(coords, axis=0).astype(np.float32),
        delays=planned_delays.astype(np.int64),
        gains=planned_gains.astype(np.float32),
        scale=scale,
        signal_indices=np.asarray(chosen_signal_indices, dtype=np.int64),
        source_ids=np.asarray([point["source_id"] for point in chosen_points], dtype=np.int64),
    )
    metadata = {
        "n_sources": args.n_sources,
        "seed": args.seed,
        "fs_hz": fs_hz,
        "n_samples": int(n_samples),
        "duration_s": n_samples / fs_hz,
        "checkpoint": str(args.checkpoint),
        "template_csv": str(args.template_csv),
        "source_points": str(args.source_points),
        "signal_dir": str(args.signal_dir),
        "max_delay_ms": args.max_delay_ms,
        "noise_std": args.noise_std,
        "selection": selection_rows,
        "delay_policy": "planned before propagation and reused for dry-source visualization plus propagated 9-sensor placement",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved demo artifacts under: {args.output_dir}")
    for name in [
        "00_selected_sources.csv",
        "01_original_waveforms.png",
        "02_selected_positions.png",
        "03_predicted_transfer_functions.png",
        "04_9sensor_mixture.png",
        "05_demo_sample.npz",
        "metadata.json",
    ]:
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
