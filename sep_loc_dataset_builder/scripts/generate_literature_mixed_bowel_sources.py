#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


EPISODE_PROFILES = [
    {"name": "SB", "cq": (1, 1), "cit": (0.102, 0.102), "prob": 0.30},
    {"name": "MB", "cq": (2, 6), "cit": (0.035, 0.102), "prob": 0.30},
    {"name": "CRS", "cq": (8, 32), "cit": (0.008, 0.035), "prob": 0.22},
    {"name": "HS", "cq": (22, 80), "cit": (0.002935, 0.008), "prob": 0.08},
    {"name": "TRANSIENT", "cq": (4, 45), "cit": (0.002935, 0.102), "prob": 0.10},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate mixed-timeline bowel sound signals constrained by the Du et al. IWC model."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-signals", type=int, default=2000)
    parser.add_argument("--fs", type=int, default=12000)
    parser.add_argument("--duration-s", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prefix", default="literature_mixed_bowel_source")
    parser.add_argument("--min-episodes", type=int, default=1)
    parser.add_argument("--max-episodes", type=int, default=3)
    parser.add_argument("--noise-std-min", type=float, default=0.0)
    parser.add_argument("--noise-std-max", type=float, default=0.004)
    parser.add_argument("--band-low-hz", type=float, default=50.0)
    parser.add_argument("--band-high-hz", type=float, default=1200.0)
    parser.add_argument("--no-band-limit", action="store_true")
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument("--episodes-csv", type=Path)
    parser.add_argument("--components-csv", type=Path)
    parser.add_argument("--save-preview-plots", action="store_true")
    parser.add_argument("--preview-count", type=int, default=24)
    return parser.parse_args()


def iwc_kernel(
    t: np.ndarray,
    t0: float,
    f_iwc_hz: float,
    e_envelope: float,
    b_shape: float,
    pm: float,
    duration_s: float,
) -> np.ndarray:
    tau = t - t0
    valid = (tau > 1.0e-6) & (tau <= duration_s)
    y = np.zeros_like(t, dtype=np.float32)
    if not np.any(valid):
        return y
    log_env = -e_envelope / tau[valid] - b_shape * np.log(tau[valid])
    env = np.exp(log_env - np.max(log_env))
    y[valid] = pm * env * np.sin(2.0 * np.pi * f_iwc_hz * tau[valid])
    return y


def band_limit_signal(signal: np.ndarray, fs: int, low_hz: float, high_hz: float) -> np.ndarray:
    if low_hz <= 0.0 and high_hz >= fs / 2.0:
        return signal.astype(np.float32, copy=False)
    spectrum = np.fft.rfft(signal.astype(np.float64))
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    keep = (freqs >= low_hz) & (freqs <= high_hz)
    spectrum[~keep] = 0.0
    return np.fft.irfft(spectrum, n=len(signal)).astype(np.float32)


def sample_log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def choose_episode_profile(rng: np.random.Generator) -> dict:
    probs = np.asarray([p["prob"] for p in EPISODE_PROFILES], dtype=np.float64)
    return EPISODE_PROFILES[int(rng.choice(len(EPISODE_PROFILES), p=probs / probs.sum()))]


def make_episode_starts(
    profile: dict,
    episode_start_s: float,
    episode_end_s: float,
    iwc_duration_s: float,
    rng: np.random.Generator,
) -> list[float]:
    available = max(0.0, episode_end_s - episode_start_s)
    if available <= 0.012:
        return []

    cq_min, cq_max = profile["cq"]
    cq = int(rng.integers(cq_min, cq_max + 1))
    if profile["name"] == "SB":
        return [float(rng.uniform(episode_start_s, max(episode_start_s + 1.0e-4, episode_end_s - iwc_duration_s)))]

    cit_low, cit_high = profile["cit"]
    if profile["name"] == "TRANSIENT":
        cit_values = [sample_log_uniform(rng, cit_low, cit_high) for _ in range(max(0, cq - 1))]
    else:
        cit_values = [
            float(np.clip(rng.uniform(0.75, 1.25) * sample_log_uniform(rng, cit_low, cit_high), 0.002935, 0.102))
            for _ in range(max(0, cq - 1))
        ]

    span = sum(cit_values) + iwc_duration_s
    max_span = max(0.008, available - 0.004)
    if span > max_span and cit_values:
        scale = max_span / max(sum(cit_values), 1.0e-6)
        cit_values = [float(np.clip(v * scale, 0.002935, 0.102)) for v in cit_values]
    first_max = max(episode_start_s, episode_end_s - (sum(cit_values) + iwc_duration_s))
    first = float(rng.uniform(episode_start_s, first_max + 1.0e-6))
    starts = [first]
    for cit in cit_values:
        next_start = starts[-1] + cit
        if next_start + 0.004 >= episode_end_s:
            break
        starts.append(float(next_start))
    return starts


def plan_episode_windows(duration_s: float, n_episodes: int, rng: np.random.Generator) -> list[tuple[float, float]]:
    if n_episodes <= 0:
        return []
    if duration_s <= 0.75:
        centers = np.sort(rng.uniform(0.030, max(0.031, duration_s - 0.030), size=n_episodes))
        widths = rng.uniform(0.080, min(0.220, duration_s), size=n_episodes)
    else:
        centers = np.sort(rng.uniform(0.150, max(0.151, duration_s - 0.150), size=n_episodes))
        widths = rng.uniform(0.160, 0.650, size=n_episodes)

    windows: list[tuple[float, float]] = []
    for center, width in zip(centers, widths):
        start = float(max(0.004, center - width / 2.0))
        end = float(min(duration_s - 0.004, center + width / 2.0))
        if end - start >= 0.020:
            windows.append((start, end))
    return windows


def generate_one(
    signal_index: int,
    fs: int,
    duration_s: float,
    rng: np.random.Generator,
    min_episodes: int,
    max_episodes: int,
    noise_std_min: float,
    noise_std_max: float,
    band_low_hz: float,
    band_high_hz: float,
    band_limit: bool,
) -> tuple[np.ndarray, np.ndarray, dict, list[dict], list[dict]]:
    t = np.arange(0.0, duration_s, 1.0 / fs, dtype=np.float32)
    signal = np.zeros_like(t, dtype=np.float32)

    n_episodes = int(rng.integers(min_episodes, max_episodes + 1))
    episode_windows = plan_episode_windows(duration_s, n_episodes, rng)
    episodes: list[dict] = []
    components: list[dict] = []
    component_index = 0

    for episode_index, (episode_start_s, episode_end_s) in enumerate(episode_windows):
        profile = choose_episode_profile(rng)
        base_freq = float(np.clip(rng.normal(400.0, 75.0), 100.0, 1000.0))
        e_envelope = float(np.clip(rng.normal(0.0495, 0.008), 0.025, 0.080))
        b_shape = float(np.clip(rng.normal(11.0, 1.2), 7.0, 15.0))
        iwc_duration_s = float(rng.uniform(0.040, 0.085))
        pm0 = float(rng.uniform(0.20, 1.0))
        starts = make_episode_starts(profile, episode_start_s, episode_end_s, iwc_duration_s, rng)
        if not starts:
            continue

        episodes.append(
            {
                "signal_index": signal_index,
                "episode_index": episode_index,
                "type": profile["name"],
                "start_s": episode_start_s,
                "end_s": episode_end_s,
                "cq": len(starts),
                "base_f_iwc_hz": base_freq,
                "E": e_envelope,
                "b": b_shape,
                "pm0": pm0,
            }
        )

        for local_index, t0 in enumerate(starts):
            pm = float(np.clip(pm0 * (0.96 ** local_index) * rng.uniform(0.55, 1.25), 0.04878, 1.0))
            f_iwc = float(np.clip(rng.normal(base_freq, 25.0), 100.0, 1000.0))
            signal += iwc_kernel(t, t0, f_iwc, e_envelope, b_shape, pm, iwc_duration_s)
            components.append(
                {
                    "signal_index": signal_index,
                    "component_index": component_index,
                    "episode_index": episode_index,
                    "type": profile["name"],
                    "t0_s": t0,
                    "f_iwc_hz": f_iwc,
                    "E": e_envelope,
                    "b": b_shape,
                    "pm": pm,
                    "iwc_duration_s": iwc_duration_s,
                }
            )
            component_index += 1

    noise_std = float(rng.uniform(noise_std_min, noise_std_max))
    if noise_std > 0.0:
        signal += rng.normal(0.0, noise_std, size=signal.shape).astype(np.float32)
    if band_limit:
        signal = band_limit_signal(signal, fs, band_low_hz, band_high_hz)
    signal -= float(np.mean(signal))
    peak = float(np.max(np.abs(signal)) + 1.0e-12)
    signal = (signal / peak).astype(np.float32)

    type_sequence = "+".join(ep["type"] for ep in episodes) if episodes else "EMPTY"
    meta = {
        "signal_index": signal_index,
        "duration_s": duration_s,
        "n_episodes": len(episodes),
        "n_components": len(components),
        "type_sequence": type_sequence,
        "noise_std_before_norm": noise_std,
        "band_low_hz": band_low_hz if band_limit else "",
        "band_high_hz": band_high_hz if band_limit else "",
        "peak_abs_after": float(np.max(np.abs(signal))),
        "rms_after": float(np.sqrt(np.mean(signal ** 2) + 1.0e-12)),
    }
    return t, signal, meta, episodes, components


def save_csv(path: Path, t: np.ndarray, signal: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        np.column_stack([t, signal]),
        delimiter=",",
        header="time_s,literature_mixed_bowel_source",
        comments="",
        fmt="%.12e",
    )


def write_dicts(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_preview(path: Path, items: list[tuple[np.ndarray, np.ndarray, dict, list[dict]]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(items)
    fig, axes = plt.subplots(n, 1, figsize=(13, max(1.55 * n, 4.0)), sharex=True, dpi=150)
    if n == 1:
        axes = [axes]
    for ax, (t, signal, meta, episodes) in zip(axes, items):
        ax.plot(t, signal, linewidth=0.85)
        for ep in episodes:
            ax.axvspan(float(ep["start_s"]), float(ep["end_s"]), alpha=0.10)
        ax.set_ylabel(str(meta["signal_index"]))
        ax.set_title(
            f"{meta['type_sequence']} | episodes={meta['n_episodes']} | IWC={meta['n_components']} | rms={meta['rms_after']:.3f}",
            fontsize=8,
        )
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.metadata_csv or (args.output_dir / "metadata.csv")
    episodes_path = args.episodes_csv or (args.output_dir / "episodes.csv")
    components_path = args.components_csv or (args.output_dir / "components.csv")
    rng = np.random.default_rng(args.seed)

    metadata_rows: list[dict] = []
    episode_rows: list[dict] = []
    component_rows: list[dict] = []
    preview_items: list[tuple[np.ndarray, np.ndarray, dict, list[dict]]] = []

    for idx in range(args.num_signals):
        t, signal, meta, episodes, components = generate_one(
            idx,
            args.fs,
            args.duration_s,
            rng,
            args.min_episodes,
            args.max_episodes,
            args.noise_std_min,
            args.noise_std_max,
            args.band_low_hz,
            args.band_high_hz,
            not args.no_band_limit,
        )
        out_csv = args.output_dir / f"{args.prefix}_{idx:04d}.csv"
        save_csv(out_csv, t, signal)
        meta["csv"] = str(out_csv)
        metadata_rows.append(meta)
        episode_rows.extend(episodes)
        component_rows.extend(components)
        if args.save_preview_plots and len(preview_items) < args.preview_count:
            preview_items.append((t, signal, meta, episodes))
        if (idx + 1) % 100 == 0 or idx + 1 == args.num_signals:
            print(f"generated {idx + 1}/{args.num_signals}", flush=True)

    write_dicts(metadata_path, metadata_rows)
    write_dicts(episodes_path, episode_rows)
    write_dicts(components_path, component_rows)
    summary = {
        "num_signals": args.num_signals,
        "fs": args.fs,
        "duration_s": args.duration_s,
        "seed": args.seed,
        "model": "Mixed timeline of Du et al. IWC-constrained episodes.",
        "band_limit_hz": None if args.no_band_limit else [args.band_low_hz, args.band_high_hz],
        "metadata_csv": str(metadata_path),
        "episodes_csv": str(episodes_path),
        "components_csv": str(components_path),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.save_preview_plots and preview_items:
        save_preview(args.output_dir / "preview_waveforms.png", preview_items)


if __name__ == "__main__":
    main()
