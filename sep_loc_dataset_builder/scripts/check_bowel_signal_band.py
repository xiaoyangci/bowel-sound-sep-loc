from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_signal(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times = []
    values = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "time_s" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a time_s column")
        value_col = next(col for col in reader.fieldnames if col != "time_s")
        for row in reader:
            times.append(float(row["time_s"]))
            values.append(float(row[value_col]))
    return np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)


def summarize(path: Path, band_low: float, band_high: float) -> dict[str, float | str | int]:
    time_s, signal = load_signal(path)
    dt = np.median(np.diff(time_s))
    fs = 1.0 / dt
    windowed = signal * np.hanning(len(signal))
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    total = max(float(power.sum()), 1.0e-30)
    band = (freqs >= band_low) & (freqs <= band_high)
    low = freqs < band_low
    high = freqs > band_high
    return {
        "file": path.name,
        "n_samples": int(len(signal)),
        "duration_s": float(time_s[-1] - time_s[0] + dt),
        "fs_hz": float(fs),
        "peak_hz": float(freqs[int(np.argmax(power))]),
        "energy_band_ratio": float(power[band].sum() / total),
        "energy_below_band_ratio": float(power[low].sum() / total),
        "energy_above_band_ratio": float(power[high].sum() / total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether time-domain source signals lie in a target frequency band.")
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--band-low", type=float, default=50.0)
    parser.add_argument("--band-high", type=float, default=1200.0)
    args = parser.parse_args()
    for path in args.paths:
        result = summarize(path, args.band_low, args.band_high)
        print(result)


if __name__ == "__main__":
    main()

