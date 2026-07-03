from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TimeSignal:
    time_s: np.ndarray
    value: np.ndarray
    fs_hz: float


def read_time_signal(path: Path) -> TimeSignal:
    time_s = []
    value = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        value_col = next(col for col in reader.fieldnames or [] if col != "time_s")
        for row in reader:
            time_s.append(float(row["time_s"]))
            value.append(float(row[value_col]))
    time = np.asarray(time_s, dtype=np.float64)
    signal = np.asarray(value, dtype=np.float32)
    fs = float(1.0 / np.median(np.diff(time)))
    return TimeSignal(time_s=time, value=signal, fs_hz=fs)


def read_transfer_function(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_sensor: dict[int, list[tuple[float, complex]]] = {}
    coord = None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sensor = int(row["point_index"])
            by_sensor.setdefault(sensor, []).append((
                float(row["freq_hz"]),
                complex(float(row["real"]), float(row["imag"])),
            ))
            if coord is None:
                coord = np.asarray([float(row["xs_mm"]), float(row["ys_mm"]), float(row["zs_mm"])], dtype=np.float32)
    sensors = sorted(by_sensor)
    freqs = np.asarray([item[0] for item in by_sensor[sensors[0]]], dtype=np.float64)
    h = np.zeros((len(sensors), len(freqs)), dtype=np.complex64)
    for i, sensor in enumerate(sensors):
        rows = sorted(by_sensor[sensor], key=lambda item: item[0])
        h[i] = np.asarray([item[1] for item in rows], dtype=np.complex64)
    if coord is None:
        raise ValueError(f"No rows found in {path}")
    return freqs, h, coord


def shift_signal(signal: np.ndarray, shift_samples: int) -> np.ndarray:
    if shift_samples <= 0:
        return signal.copy()
    out = np.zeros_like(signal)
    if shift_samples < len(signal):
        out[shift_samples:] = signal[:-shift_samples]
    return out


def propagate_source(signal: np.ndarray, fs_hz: float, tf_freqs: np.ndarray, tf_h: np.ndarray) -> np.ndarray:
    fft_freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs_hz)
    source_fft = np.fft.rfft(signal)
    responses = []
    for sensor_h in tf_h:
        real = np.interp(fft_freqs, tf_freqs, sensor_h.real, left=0.0, right=0.0)
        imag = np.interp(fft_freqs, tf_freqs, sensor_h.imag, left=0.0, right=0.0)
        band = (fft_freqs >= float(tf_freqs.min())) & (fft_freqs <= float(tf_freqs.max()))
        h_interp = (real + 1j * imag) * band
        responses.append(np.fft.irfft(source_fft * h_interp, n=len(signal)).astype(np.float32))
    return np.stack(responses, axis=0)


def write_metadata(path: Path, metadata: dict) -> None:
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

