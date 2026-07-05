#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import torch


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
SEP_LOC_ROOT = PROJECT_ROOT / "sep_loc"
if str(SEP_LOC_ROOT) not in sys.path:
    sys.path.insert(0, str(SEP_LOC_ROOT))

from separation_localization.data import SepLocDataset, coord_scale
from separation_localization.losses import align_outputs_to_targets, si_sdr_db
from separation_localization.model import build_sep_loc_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an explanatory visual demo for the long sep-loc pipeline.")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "sep_loc_dataset_builder" / "runs" / "sep_loc_dataset_long_mixed_n3")
    parser.add_argument("--checkpoint", type=Path, default=SEP_LOC_ROOT / "runs" / "sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2" / "best.pt")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=THIS_DIR / "visual_results" / "long_pipeline_sample0")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--activity-threshold-ratio", type=float, default=0.08)
    parser.add_argument("--envelope-ms", type=float, default=20.0)
    parser.add_argument("--min-event-ms", type=float, default=40.0)
    parser.add_argument("--merge-gap-ms", type=float, default=80.0)
    parser.add_argument(
        "--show-energy-highlight",
        action="store_true",
        help="Overlay energy-derived active regions on waveform plots. Off by default because these are visual heuristics, not labels.",
    )
    return parser.parse_args()


def load_npz_sample(dataset_dir: Path, split: str, sample_index: int) -> tuple[Path, dict[str, np.ndarray]]:
    files = sorted((dataset_dir / split).glob("sample_*.npz"))
    if not files:
        raise FileNotFoundError(f"No sample_*.npz under {dataset_dir / split}")
    path = files[sample_index]
    with np.load(path) as item:
        return path, {key: item[key] for key in item.files}


def load_model(checkpoint: Path, device: torch.device) -> tuple[torch.nn.Module, dict, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    train_args = ckpt["args"]
    cfg = ckpt.get("model_config", {})
    n_sources = int(cfg.get("n_sources", ckpt.get("metadata", {}).get("n_sources", 3)))
    model_type = str(cfg.get("model_type", train_args.get("model_type", "tcn")))
    model = build_sep_loc_model(
        model_type=model_type,
        n_sources=n_sources,
        hidden=int(train_args.get("hidden", 128)),
        depth=int(train_args.get("depth", 8)),
        dropout=float(train_args.get("dropout", 0.05)),
        tasnet_encoder_dim=int(cfg.get("tasnet_encoder_dim", train_args.get("tasnet_encoder_dim", 128))),
        tasnet_encoder_kernel=int(cfg.get("tasnet_encoder_kernel", train_args.get("tasnet_encoder_kernel", 32))),
        tasnet_encoder_stride=int(cfg.get("tasnet_encoder_stride", train_args.get("tasnet_encoder_stride", 16))),
        tasnet_mask_nonlinear=str(cfg.get("tasnet_mask_nonlinear", train_args.get("tasnet_mask_nonlinear", "relu"))),
        tasnet_separator=str(cfg.get("tasnet_separator", train_args.get("tasnet_separator", "tcn"))),
        dprnn_chunk_size=int(cfg.get("dprnn_chunk_size", train_args.get("dprnn_chunk_size", 64))),
        dprnn_hop_size=int(cfg.get("dprnn_hop_size", train_args.get("dprnn_hop_size", 32))),
        channel_attention=bool(cfg.get("channel_attention", train_args.get("channel_attention", False))),
        channel_attention_dim=int(cfg.get("channel_attention_dim", train_args.get("channel_attention_dim", 32))),
        channel_attention_heads=int(cfg.get("channel_attention_heads", train_args.get("channel_attention_heads", 4))),
        channel_attention_stride=int(cfg.get("channel_attention_stride", train_args.get("channel_attention_stride", 16))),
        spatial_loc_fusion=bool(cfg.get("spatial_loc_fusion", train_args.get("spatial_loc_fusion", False))),
        source_conditioned_loc=bool(cfg.get("source_conditioned_loc", train_args.get("source_conditioned_loc", False))),
        detach_loc_backbone=bool(cfg.get("detach_loc_backbone", train_args.get("detach_loc_backbone", False))),
    )
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.to(device).eval()
    return model, train_args, cfg


def moving_average(x: np.ndarray, width: int) -> np.ndarray:
    width = max(1, int(width))
    kernel = np.ones(width, dtype=np.float32) / float(width)
    return np.convolve(x.astype(np.float32), kernel, mode="same")


def merge_runs(runs: list[tuple[int, int]], min_len: int, merge_gap: int) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(runs):
        if end <= start or end - start < min_len:
            continue
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(int(start), int(end)) for start, end in merged]


def envelope_runs(y: np.ndarray, fs_hz: float, threshold_ratio: float, envelope_ms: float, min_event_ms: float, merge_gap_ms: float) -> list[tuple[int, int]]:
    envelope_width = max(1, int(round(envelope_ms * 1.0e-3 * fs_hz)))
    envelope = np.sqrt(moving_average(np.square(y), envelope_width))
    threshold = float(envelope.max() * threshold_ratio)
    if threshold <= 1.0e-12:
        return []
    mask = envelope >= threshold
    runs: list[tuple[int, int]] = []
    start = None
    for idx, active in enumerate(mask.tolist()):
        if active and start is None:
            start = idx
        elif not active and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    min_len = int(round(min_event_ms * 1.0e-3 * fs_hz))
    merge_gap = int(round(merge_gap_ms * 1.0e-3 * fs_hz))
    return merge_runs(runs, min_len=min_len, merge_gap=merge_gap)


def source_intervals(sample: dict[str, np.ndarray], slot: int, fs_hz: float, args: argparse.Namespace) -> list[tuple[int, int]]:
    if {"event_mask", "event_source_slot", "event_start_samples", "event_end_samples"}.issubset(sample):
        valid = sample["event_mask"] > 0.5
        slots = sample["event_source_slot"][valid].astype(int)
        starts = sample["event_start_samples"][valid].astype(int)
        ends = sample["event_end_samples"][valid].astype(int)
        runs = [(start, end) for src_slot, start, end in zip(slots, starts, ends) if src_slot == slot]
        return merge_runs(
            runs,
            min_len=int(round(args.min_event_ms * 1.0e-3 * fs_hz)),
            merge_gap=int(round(args.merge_gap_ms * 1.0e-3 * fs_hz)),
        )
    return envelope_runs(
        sample["dry_sources"][slot],
        fs_hz=fs_hz,
        threshold_ratio=args.activity_threshold_ratio,
        envelope_ms=args.envelope_ms,
        min_event_ms=args.min_event_ms,
        merge_gap_ms=args.merge_gap_ms,
    )


def normalize_global(x: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(x))
    return x / np.maximum(scale, 1.0e-8)


def slot_label(sample: dict[str, np.ndarray], slot: int) -> str:
    parts = [f"source {slot}"]
    if "source_ids" in sample:
        parts.append(f"point_id={int(sample['source_ids'][slot])}")
    if "signal_indices" in sample:
        parts.append(f"signal_idx={int(sample['signal_indices'][slot])}")
    if "delays" in sample:
        parts.append(f"delay={int(sample['delays'][slot])} samples")
    if "gains" in sample:
        parts.append(f"gain={float(sample['gains'][slot]):.3f}")
    return " | ".join(parts)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_table(path: Path, rows: list[dict], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(rows[0].keys())
    values = [[row[key] for key in keys] for row in rows]
    fig, ax = plt.subplots(figsize=(14, max(2.8, 0.55 * len(rows) + 1.6)), dpi=160)
    ax.axis("off")
    ax.set_title(title, fontsize=13, pad=12)
    table = ax.table(cellText=values, colLabels=keys, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_rows(
    path: Path,
    t: np.ndarray,
    rows: np.ndarray,
    labels: list[str],
    title: str,
    ylabel: str,
    intervals: list[list[tuple[int, int]]] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = rows.shape[0]
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, max(2.3, 1.25 * n_rows)), dpi=160, sharex=True)
    axes = np.atleast_1d(axes)
    fig.suptitle(title)
    for idx, ax in enumerate(axes):
        if intervals is not None:
            for start, end in intervals[idx]:
                ax.axvspan(t[start], t[min(end, len(t) - 1)], color="tab:green", alpha=0.18)
        ax.plot(t, rows[idx], linewidth=0.65)
        ax.set_ylabel(labels[idx], rotation=0, labelpad=42, va="center")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.18)
    axes[-1].set_xlabel("Time (s)")
    fig.text(0.012, 0.5, ylabel, va="center", rotation="vertical")
    fig.tight_layout(rect=(0.025, 0, 1, 0.965))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_true_pred_dry(
    path: Path,
    t: np.ndarray,
    true_dry: np.ndarray,
    pred_dry: np.ndarray,
    intervals: list[list[tuple[int, int]]] | None,
    labels: list[str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = true_dry.shape[0]
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, max(3.0, 1.55 * n_rows)), dpi=160, sharex=True)
    axes = np.atleast_1d(axes)
    fig.suptitle("Dry source separation: ground truth vs model prediction")
    for idx, ax in enumerate(axes):
        if intervals is not None:
            for start, end in intervals[idx]:
                ax.axvspan(t[start], t[min(end, len(t) - 1)], color="tab:green", alpha=0.15)
        scale = max(float(np.max(np.abs(true_dry[idx]))), float(np.max(np.abs(pred_dry[idx]))), 1.0e-8)
        ax.plot(t, true_dry[idx] / scale, linewidth=0.75, label="true dry")
        ax.plot(t, pred_dry[idx] / scale, linewidth=0.7, alpha=0.82, label="pred dry")
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel(f"src {idx}", rotation=0, labelpad=38, va="center")
        ax.set_title(labels[idx], loc="left", fontsize=8)
        ax.grid(True, alpha=0.18)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_3d_positions(path: Path, true_coords: np.ndarray, pred_coords: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.5, 6.5), dpi=170)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(true_coords[:, 0], true_coords[:, 1], true_coords[:, 2], c="tab:blue", s=60, label="true")
    ax.scatter(pred_coords[:, 0], pred_coords[:, 1], pred_coords[:, 2], c="tab:orange", s=60, label="pred")
    for idx in range(true_coords.shape[0]):
        ax.plot(
            [true_coords[idx, 0], pred_coords[idx, 0]],
            [true_coords[idx, 1], pred_coords[idx, 1]],
            [true_coords[idx, 2], pred_coords[idx, 2]],
            color="gray",
            linewidth=1.2,
            alpha=0.8,
        )
        ax.text(true_coords[idx, 0], true_coords[idx, 1], true_coords[idx, 2], f"T{idx}", fontsize=9)
        ax.text(pred_coords[idx, 0], pred_coords[idx, 1], pred_coords[idx, 2], f"P{idx}", fontsize=9)
    ax.set_title("3D source localization: true vs predicted")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_overview(path: Path, image_paths: list[Path], title: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    images = [Image.open(p).convert("RGB") for p in image_paths if p.exists()]
    if not images:
        return
    target_width = 1600
    resized = []
    for img in images:
        scale = target_width / img.width
        resized.append(img.resize((target_width, int(img.height * scale))))
    title_h = 70
    gap = 18
    total_h = title_h + sum(img.height for img in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (target_width, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 20), title, fill=(20, 20, 20))
    y = title_h
    for img in resized:
        canvas.paste(img, (0, y))
        y += img.height + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.dataset_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    sample_path, sample = load_npz_sample(args.dataset_dir, args.split, args.sample_index)
    ds = SepLocDataset(args.dataset_dir, args.split)
    batch = ds[args.sample_index]

    fs_hz = float(metadata.get("fs_hz", metadata.get("sample_rate", 12000.0)))
    n_samples = int(sample["mixture"].shape[-1])
    t = np.arange(n_samples, dtype=np.float32) / fs_hz
    n_sources = int(sample["dry_sources"].shape[0])
    intervals = [source_intervals(sample, slot, fs_hz, args) for slot in range(n_sources)]
    plot_intervals = intervals if args.show_energy_highlight else None

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    model, train_args, cfg = load_model(args.checkpoint, device)
    batch_device = {key: value.unsqueeze(0).to(device) for key, value in batch.items()}
    with torch.no_grad():
        outputs = model(batch_device["mixture"])
        pred_sources, pred_dry, pred_coords_norm, perm = align_outputs_to_targets(
            outputs,
            batch_device,
            separation_weight=float(train_args.get("separation_weight", 1.0)),
            coord_weight=float(train_args.get("coord_weight", 0.2)),
            dry_weight=float(train_args.get("dry_weight", 0.0)),
        )
    scale = torch.tensor(coord_scale(), dtype=torch.float32, device=device).view(1, 1, 3)
    true_coords = batch_device["coords_mm"][0].detach().cpu().numpy()
    pred_coords = (pred_coords_norm * scale)[0].detach().cpu().numpy()
    true_dry = batch_device["dry_sources"][0].detach().cpu().numpy()
    pred_dry_np = pred_dry[0].detach().cpu().numpy() if pred_dry is not None else np.zeros_like(true_dry)
    dry_sisdr = si_sdr_db(pred_dry[0], batch_device["dry_sources"][0]).detach().cpu().numpy() if pred_dry is not None else np.full(n_sources, np.nan)
    coord_err = np.linalg.norm(pred_coords - true_coords, axis=1)
    dry_mse = np.mean((pred_dry_np - true_dry) ** 2, axis=1)

    info_rows = []
    for slot in range(n_sources):
        delay_samples = int(sample["delays"][slot]) if "delays" in sample else 0
        info_rows.append(
            {
                "slot": slot,
                "point_id": int(sample["source_ids"][slot]) if "source_ids" in sample else "",
                "signal_idx": int(sample["signal_indices"][slot]) if "signal_indices" in sample else "",
                "x_mm": f"{float(true_coords[slot, 0]):.2f}",
                "y_mm": f"{float(true_coords[slot, 1]):.2f}",
                "z_mm": f"{float(true_coords[slot, 2]):.2f}",
                "delay_ms": f"{delay_samples / fs_hz * 1000.0:.2f}",
                "gain": f"{float(sample['gains'][slot]):.4f}" if "gains" in sample else "",
            }
        )
    write_csv(args.output_dir / "00_sample_info.csv", info_rows)
    plot_table(args.output_dir / "00_sample_info.png", info_rows, "Selected long-time sample information")

    metric_rows = []
    for slot in range(n_sources):
        metric_rows.append(
            {
                "slot": slot,
                "matched_pred_slot": int(perm[0, slot].detach().cpu()),
                "coord_error_mm": f"{coord_err[slot]:.3f}",
                "dry_mse": f"{dry_mse[slot]:.6g}",
                "dry_si_sdr_db": f"{float(dry_sisdr[slot]):.3f}",
            }
        )
    write_csv(args.output_dir / "06_sample_metrics.csv", metric_rows)
    plot_table(args.output_dir / "06_sample_metrics.png", metric_rows, "Per-source separation/localization metrics")

    position_rows = []
    for slot in range(n_sources):
        position_rows.append(
            {
                "slot": slot,
                "true_x": f"{true_coords[slot, 0]:.3f}",
                "true_y": f"{true_coords[slot, 1]:.3f}",
                "true_z": f"{true_coords[slot, 2]:.3f}",
                "pred_x": f"{pred_coords[slot, 0]:.3f}",
                "pred_y": f"{pred_coords[slot, 1]:.3f}",
                "pred_z": f"{pred_coords[slot, 2]:.3f}",
                "error_mm": f"{coord_err[slot]:.3f}",
            }
        )
    write_csv(args.output_dir / "05_position_comparison.csv", position_rows)
    plot_3d_positions(args.output_dir / "05_position_3d_scatter.png", true_coords, pred_coords)

    labels = [slot_label(sample, slot) for slot in range(n_sources)]
    dry_norm = normalize_global(sample["dry_sources"].astype(np.float32))
    plot_rows(
        args.output_dir / "01_dry_sources_separate_global_norm.png",
        t,
        dry_norm,
        [f"src {idx}" for idx in range(n_sources)],
        "Ground-truth dry sources, separated by source slot (global-normalized)",
        "global-normalized dry amplitude",
        intervals=plot_intervals,
        ylim=(-1.05, 1.05),
    )

    for slot in range(n_sources):
        contribution = sample["sources"][slot].astype(np.float32)
        slot_intervals = [intervals[slot] for _ in range(contribution.shape[0])]
        plot_rows(
            args.output_dir / f"02_source_{slot:02d}_contribution_9sensors_global_norm.png",
            t,
            normalize_global(contribution),
            [f"S{i}" for i in range(contribution.shape[0])],
            f"True propagated contribution, {labels[slot]} (global-normalized)",
            "global-normalized sensor contribution",
            intervals=slot_intervals if args.show_energy_highlight else None,
            ylim=(-1.05, 1.05),
        )

    plot_rows(
        args.output_dir / "03_mixture_9sensors_global_norm.png",
        t,
        normalize_global(sample["mixture"].astype(np.float32)),
        [f"S{i}" for i in range(sample["mixture"].shape[0])],
        "Model input: 9-sensor long-time mixture (global-normalized)",
        "global-normalized mixture amplitude",
        intervals=None,
        ylim=(-1.05, 1.05),
    )

    plot_true_pred_dry(
        args.output_dir / "04_dry_source_true_vs_pred.png",
        t,
        true_dry,
        pred_dry_np,
        plot_intervals,
        labels,
    )

    run_summary = {
        "dataset_dir": str(args.dataset_dir),
        "checkpoint": str(args.checkpoint),
        "sample_path": str(sample_path),
        "split": args.split,
        "sample_index": args.sample_index,
        "fs_hz": fs_hz,
        "duration_s": n_samples / fs_hz,
        "n_sources": n_sources,
        "pit_perm_target_to_pred": perm[0].detach().cpu().tolist(),
        "mean_coord_error_mm": float(np.mean(coord_err)),
        "mean_dry_si_sdr_db": float(np.mean(dry_sisdr)),
        "model_config": cfg,
        "show_energy_highlight": bool(args.show_energy_highlight),
        "energy_highlight_note": "Energy-derived visual heuristic only; not a training label." if args.show_energy_highlight else "Disabled for clean reporting.",
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    make_overview(
        args.output_dir / "07_pipeline_overview.png",
        [
            args.output_dir / "00_sample_info.png",
            args.output_dir / "01_dry_sources_separate_global_norm.png",
            args.output_dir / "03_mixture_9sensors_global_norm.png",
            args.output_dir / "04_dry_source_true_vs_pred.png",
            args.output_dir / "05_position_3d_scatter.png",
            args.output_dir / "06_sample_metrics.png",
        ],
        "Long-time bowel sound separation/localization visual pipeline",
    )

    print(json.dumps(run_summary, indent=2, ensure_ascii=False))
    print(f"[saved] {args.output_dir}")


if __name__ == "__main__":
    main()
