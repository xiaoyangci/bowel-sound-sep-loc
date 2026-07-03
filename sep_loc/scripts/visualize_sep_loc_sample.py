#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
MLP_ROOT = Path(__file__).resolve().parents[2] / "mlp"
if MLP_ROOT.exists():
    sys.path.insert(0, str(MLP_ROOT))

from separation_localization.data import SepLocDataset, coord_scale
from separation_localization.losses import align_outputs_to_targets, si_sdr_db
from separation_localization.model import build_sep_loc_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize one sep-loc test sample with true/predicted dry sources and coordinates.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, help="Override dataset dir; defaults to checkpoint training args.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="sample")
    parser.add_argument("--dry-weight", type=float, help="PIT dry-source weight; defaults to checkpoint args.")
    return parser.parse_args()


def load_model(ckpt: dict, ds: SepLocDataset, device: torch.device) -> torch.nn.Module:
    train_args = ckpt["args"]
    model_config = ckpt.get("model_config", {})
    n_sources = int(model_config.get("n_sources", ckpt.get("metadata", {}).get("n_sources", ds.n_sources)))
    model = build_sep_loc_model(
        n_sources=n_sources,
        hidden=int(train_args.get("hidden", 128)),
        depth=int(train_args.get("depth", 8)),
        dropout=float(train_args.get("dropout", 0.05)),
        encoder_dim=int(model_config.get("encoder_dim", model_config.get("tasnet_encoder_dim", train_args.get("encoder_dim", train_args.get("tasnet_encoder_dim", 128))))),
        encoder_kernel=int(model_config.get("encoder_kernel", model_config.get("tasnet_encoder_kernel", train_args.get("encoder_kernel", train_args.get("tasnet_encoder_kernel", 32))))),
        encoder_stride=int(model_config.get("encoder_stride", model_config.get("tasnet_encoder_stride", train_args.get("encoder_stride", train_args.get("tasnet_encoder_stride", 16))))),
        mask_nonlinear=str(model_config.get("mask_nonlinear", model_config.get("tasnet_mask_nonlinear", train_args.get("mask_nonlinear", train_args.get("tasnet_mask_nonlinear", "sigmoid"))))),
        dprnn_chunk_size=int(model_config.get("dprnn_chunk_size", train_args.get("dprnn_chunk_size", 64))),
        dprnn_hop_size=int(model_config.get("dprnn_hop_size", train_args.get("dprnn_hop_size", 32))),
        detach_loc_backbone=bool(model_config.get("detach_loc_backbone", train_args.get("detach_loc_backbone", False))),
    )
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.to(device)
    model.eval()
    return model


def plot_sample(
    output_png: Path,
    t_ms: np.ndarray,
    true_dry: np.ndarray,
    pred_dry: np.ndarray,
    true_coords: np.ndarray,
    pred_coords: np.ndarray,
    delays_ms: np.ndarray,
    gains: np.ndarray,
    dry_sisdr: np.ndarray,
    coord_error: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_sources = true_dry.shape[0]
    colors = plt.get_cmap("tab10").colors
    fig = plt.figure(figsize=(12, 2.7 * (n_sources + 2)), dpi=170)
    grid = fig.add_gridspec(n_sources + 2, 1, hspace=0.42)

    ax = fig.add_subplot(grid[0, 0])
    for k in range(n_sources):
        ax.plot(t_ms, true_dry[k], linewidth=1.0, color=colors[k % len(colors)], label=f"true S{k}")
        ax.axvline(delays_ms[k], color=colors[k % len(colors)], linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_title("True dry sources in one sample (shifted and gain-scaled)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=max(1, min(n_sources, 4)))

    ax = fig.add_subplot(grid[1, 0], sharex=ax)
    for k in range(n_sources):
        ax.plot(t_ms, true_dry[k], linewidth=0.9, color=colors[k % len(colors)], alpha=0.35)
        ax.plot(t_ms, pred_dry[k], linewidth=1.0, color=colors[k % len(colors)], label=f"pred S{k}")
    ax.set_title("Predicted separated dry sources overlaid with true sources")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=max(1, min(n_sources, 4)))

    for k in range(n_sources):
        ax = fig.add_subplot(grid[k + 2, 0], sharex=ax)
        ax.plot(t_ms, true_dry[k], linewidth=1.0, label="true", color="black", alpha=0.78)
        ax.plot(t_ms, pred_dry[k], linewidth=1.0, label="pred", color=colors[k % len(colors)], alpha=0.9)
        ax.axvline(delays_ms[k], color="gray", linestyle="--", linewidth=0.9, alpha=0.65)
        title = (
            f"S{k}: delay={delays_ms[k]:.2f} ms, gain={gains[k]:.2f}, "
            f"dry SI-SDR={dry_sisdr[k]:.2f} dB, coord error={coord_error[k]:.2f} mm\n"
            f"true=({true_coords[k,0]:.1f}, {true_coords[k,1]:.1f}, {true_coords[k,2]:.1f}) mm, "
            f"pred=({pred_coords[k,0]:.1f}, {pred_coords[k,1]:.1f}, {pred_coords[k,2]:.1f}) mm"
        )
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(f"S{k}")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
    ax.set_xlabel("Time (ms)")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)


def plot_model_input(
    output_png: Path,
    t_ms: np.ndarray,
    mixture: np.ndarray,
    clean_mixture: np.ndarray,
    noise: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_sensors = mixture.shape[0]
    fig = plt.figure(figsize=(12, 1.75 * (n_sensors + 2)), dpi=170)
    grid = fig.add_gridspec(n_sensors + 2, 1, hspace=0.24)

    ax = fig.add_subplot(grid[0, 0])
    ax.plot(t_ms, np.sqrt(np.mean(mixture ** 2, axis=0)), linewidth=1.0, label="noisy input RMS")
    ax.plot(t_ms, np.sqrt(np.mean(clean_mixture ** 2, axis=0)), linewidth=1.0, alpha=0.75, label="clean mixture RMS")
    ax.set_title("Model input overview: 9-sensor noisy mixture")
    ax.set_ylabel("RMS")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")

    ax = fig.add_subplot(grid[1, 0], sharex=ax)
    ax.plot(t_ms, np.sqrt(np.mean(noise ** 2, axis=0)), linewidth=1.0, color="tab:red", label="estimated noise RMS")
    ax.set_title("Estimated normalized noise = model input - clean source sum")
    ax.set_ylabel("RMS")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")

    limit = float(np.max(np.abs(mixture))) if mixture.size else 1.0
    limit = max(limit, 1.0e-6)
    for sensor_idx in range(n_sensors):
        ax = fig.add_subplot(grid[sensor_idx + 2, 0], sharex=ax)
        ax.plot(t_ms, mixture[sensor_idx], linewidth=0.9, color="tab:blue", label="model input")
        ax.plot(t_ms, clean_mixture[sensor_idx], linewidth=0.75, color="black", alpha=0.45, label="clean sum")
        ax.set_ylim(-1.05 * limit, 1.05 * limit)
        ax.set_ylabel(f"S{sensor_idx}")
        ax.grid(True, alpha=0.2)
        if sensor_idx == 0:
            ax.legend(loc="upper right")
    ax.set_xlabel("Time (ms)")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    train_args = ckpt["args"]
    dataset_dir = args.dataset_dir or Path(train_args["dataset_dir"])
    ds = SepLocDataset(dataset_dir, args.split)
    if args.sample_index < 0 or args.sample_index >= len(ds):
        raise IndexError(f"--sample-index must be in [0, {len(ds) - 1}], got {args.sample_index}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ckpt, ds, device)
    batch = ds[args.sample_index]
    batch_device = {key: value.unsqueeze(0).to(device) for key, value in batch.items()}
    with torch.no_grad():
        outputs = model(batch_device["mixture"])
        dry_weight = float(args.dry_weight if args.dry_weight is not None else train_args.get("dry_weight", 0.0))
        _, pred_dry, pred_coords_norm, _ = align_outputs_to_targets(
            outputs,
            batch_device,
            separation_weight=float(train_args.get("separation_weight", 1.0)),
            coord_weight=float(train_args.get("coord_weight", 0.2)),
            dry_weight=dry_weight,
        )

    scale = torch.tensor(coord_scale(), dtype=torch.float32, device=device).view(1, 1, 3)
    pred_coords = (pred_coords_norm * scale)[0].detach().cpu().numpy()
    true_coords = batch_device["coords_mm"][0].detach().cpu().numpy()
    true_dry = batch_device["dry_sources"][0].detach().cpu().numpy()
    mixture = batch_device["mixture"][0].detach().cpu().numpy()
    true_sensor_sources = batch_device["sources"][0].detach().cpu().numpy()
    clean_mixture = true_sensor_sources.sum(axis=0)
    noise = mixture - clean_mixture
    pred_dry_np = pred_dry[0].detach().cpu().numpy()
    dry_sdr = si_sdr_db(pred_dry[0], batch_device["dry_sources"][0]).detach().cpu().numpy()
    coord_error = np.linalg.norm(pred_coords - true_coords, axis=1)
    fs_hz = float(ds.metadata.get("fs_hz", 1.0))
    t_ms = np.arange(true_dry.shape[-1], dtype=np.float32) / fs_hz * 1000.0
    delays = batch_device["delays"][0].detach().cpu().numpy().reshape(-1)
    delays_ms = delays / fs_hz * 1000.0
    gains = batch_device["gains"][0].detach().cpu().numpy().reshape(-1)

    output_png = args.output_dir / f"{args.prefix}_{args.split}_{args.sample_index:06d}_dry_compare.png"
    plot_sample(output_png, t_ms, true_dry, pred_dry_np, true_coords, pred_coords, delays_ms, gains, dry_sdr, coord_error)
    print(f"saved: {output_png}")
    input_png = args.output_dir / f"{args.prefix}_{args.split}_{args.sample_index:06d}_model_input_9sensors.png"
    plot_model_input(input_png, t_ms, mixture, clean_mixture, noise)
    print(f"saved: {input_png}")


if __name__ == "__main__":
    main()
