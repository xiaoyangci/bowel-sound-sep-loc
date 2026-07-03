from __future__ import annotations

import argparse
import csv
from itertools import permutations
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

MLP_ROOT = Path(__file__).resolve().parents[1] / "mlp"
if MLP_ROOT.exists():
    sys.path.insert(0, str(MLP_ROOT))

from separation_localization.data import SepLocDataset, coord_scale
from separation_localization.losses import align_outputs_to_targets, gaussian_score, si_sdr_db
from separation_localization.model import build_sep_loc_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate time-domain separation/localization model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-pit-diagnostics-csv", type=Path, help="Write per-sample PIT matching diagnostics.")
    parser.add_argument("--output-pit-diagnostics-json", type=Path, help="Write PIT matching conflict summary.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gaussian-sigma-mm", type=float, default=20.0)
    parser.add_argument("--dry-weight", type=float, help="PIT dry-source weight used for evaluation matching; defaults to checkpoint args.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    parser.add_argument("--save-separation-plots", type=Path, help="Save best/worst separated-source waveform plots under this directory.")
    parser.add_argument("--num-separation-plots", type=int, default=3, help="Number of best and worst separated source instances to plot.")
    parser.add_argument("--plot-target", choices=["dry", "sensor"], default="dry", help="Plot dry source waveform or propagated 9-sensor contribution.")
    parser.add_argument(
        "--plot-view",
        choices=["all", "rms", "mean", "sensor"],
        default="all",
        help="How to visualize the 9-channel separated source. all plots all sensors; rms/mean aggregate them; sensor plots one channel.",
    )
    parser.add_argument("--plot-sensor", type=int, default=0, help="Sensor channel index used only when --plot-view sensor.")
    return parser.parse_args()


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def _keep_candidate(candidates: list[dict], candidate: dict, limit: int, best: bool) -> None:
    if limit <= 0:
        return
    candidates.append(candidate)
    candidates.sort(key=lambda item: item["si_sdr_db_mean9"], reverse=best)
    del candidates[limit:]


def _plot_waveform(path: Path, t_ms: np.ndarray, y: np.ndarray, title: str, ylabel: str, ylim: tuple[float, float] | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    if y.ndim == 1:
        fig, ax = plt.subplots(figsize=(10, 3.2), dpi=160)
        ax.plot(t_ms, y, linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.25)
    else:
        n_sensors = y.shape[0]
        fig, axes = plt.subplots(n_sensors, 1, figsize=(10, max(2.0, 1.35 * n_sensors)), dpi=160, sharex=True)
        axes = np.atleast_1d(axes)
        fig.suptitle(title)
        for idx, ax in enumerate(axes):
            ax.plot(t_ms, y[idx], linewidth=0.8)
            ax.set_ylabel(f"S{idx}")
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.2)
        axes[-1].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_overlay(path: Path, t_ms: np.ndarray, true_y: np.ndarray, pred_y: np.ndarray, title: str, ylim: tuple[float, float] | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    if true_y.ndim == 1:
        fig, ax = plt.subplots(figsize=(10, 3.2), dpi=160)
        ax.plot(t_ms, true_y, linewidth=1.0, label="true source")
        ax.plot(t_ms, pred_y, linewidth=1.0, alpha=0.8, label="separated prediction")
        ax.set_title(title)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Normalized amplitude")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.25)
    else:
        n_sensors = true_y.shape[0]
        fig, axes = plt.subplots(n_sensors, 1, figsize=(10, max(2.0, 1.35 * n_sensors)), dpi=160, sharex=True)
        axes = np.atleast_1d(axes)
        fig.suptitle(title)
        for idx, ax in enumerate(axes):
            ax.plot(t_ms, true_y[idx], linewidth=0.8, label="true")
            ax.plot(t_ms, pred_y[idx], linewidth=0.8, alpha=0.8, label="pred")
            ax.set_ylabel(f"S{idx}")
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.2)
        axes[0].legend(loc="upper right")
        axes[-1].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def select_plot_wave(source: torch.Tensor, plot_view: str, plot_sensor: int) -> np.ndarray:
    if plot_view == "all":
        return source.detach().cpu().numpy().copy()
    if plot_view == "rms":
        return torch.sqrt(source.pow(2).mean(dim=0)).detach().cpu().numpy().copy()
    if plot_view == "mean":
        return source.mean(dim=0).detach().cpu().numpy().copy()
    if plot_sensor < 0 or plot_sensor >= source.shape[0]:
        raise ValueError(f"--plot-sensor must be in [0, {source.shape[0] - 1}], got {plot_sensor}")
    return source[plot_sensor].detach().cpu().numpy().copy()


def _perm_text(perm: torch.Tensor | list[int] | tuple[int, ...]) -> str:
    if isinstance(perm, torch.Tensor):
        values = perm.detach().cpu().tolist()
    else:
        values = list(perm)
    return "-".join(str(int(value)) for value in values)


def _best_perm_from_pair(pair: torch.Tensor, minimize_sum: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    n_sources = pair.shape[1]
    perms = torch.tensor(tuple(permutations(range(n_sources))), dtype=torch.long, device=pair.device)
    target_idx = torch.arange(n_sources, device=pair.device)
    values = []
    for perm in perms:
        selected = pair[:, target_idx, perm]
        values.append(selected.sum(dim=1) if minimize_sum else selected.mean(dim=1))
    values_t = torch.stack(values, dim=1)
    best_idx = torch.argmin(values_t, dim=1)
    batch_idx = torch.arange(pair.shape[0], device=pair.device)
    return perms[best_idx], values_t[batch_idx, best_idx]


def _value_for_perm(pair: torch.Tensor, perm: torch.Tensor, minimize_sum: bool = False) -> torch.Tensor:
    target_idx = torch.arange(pair.shape[1], device=pair.device).unsqueeze(0).expand(pair.shape[0], -1)
    selected = pair.gather(2, perm.unsqueeze(1).expand(-1, pair.shape[1], -1)).gather(2, target_idx.unsqueeze(2)).squeeze(2)
    return selected.sum(dim=1) if minimize_sum else selected.mean(dim=1)


def _pit_diagnostics_for_batch(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    combined_perm: torch.Tensor,
    scale: torch.Tensor,
    first_sample_index: int,
) -> list[dict]:
    pred_sources = outputs["sources"]
    true_sources = batch["sources"]
    pred_dry = outputs.get("dry_sources")
    true_dry = batch.get("dry_sources")

    sensor_pair = (pred_sources.unsqueeze(2) - true_sources.unsqueeze(1)).pow(2).mean(dim=(3, 4)).transpose(1, 2)
    sensor_perm, sensor_best = _best_perm_from_pair(sensor_pair)
    sensor_current = _value_for_perm(sensor_pair, combined_perm)

    pred_coords_mm = outputs["coords_norm"] * scale
    true_coords_mm = batch["coords_mm"]
    coord_pair = torch.linalg.norm(true_coords_mm.unsqueeze(2) - pred_coords_mm.unsqueeze(1), dim=3)
    coord_perm, coord_best = _best_perm_from_pair(coord_pair)
    coord_current = _value_for_perm(coord_pair, combined_perm)

    if pred_dry is not None and true_dry is not None:
        dry_pair = (pred_dry.unsqueeze(2) - true_dry.unsqueeze(1)).pow(2).mean(dim=3).transpose(1, 2)
        dry_perm, dry_best = _best_perm_from_pair(dry_pair)
        dry_current = _value_for_perm(dry_pair, combined_perm)
    else:
        dry_perm = combined_perm
        dry_best = torch.zeros(combined_perm.shape[0], device=combined_perm.device)
        dry_current = torch.zeros_like(dry_best)

    rows = []
    for b in range(combined_perm.shape[0]):
        combined_text = _perm_text(combined_perm[b])
        dry_text = _perm_text(dry_perm[b])
        coord_text = _perm_text(coord_perm[b])
        sensor_text = _perm_text(sensor_perm[b])
        rows.append({
            "sample_index": first_sample_index + b,
            "combined_pit_perm": combined_text,
            "dry_waveform_pit_perm": dry_text,
            "sensor_pit_perm": sensor_text,
            "coord_pit_perm": coord_text,
            "dry_vs_coord_conflict": dry_text != coord_text,
            "combined_vs_dry_conflict": combined_text != dry_text,
            "combined_vs_coord_conflict": combined_text != coord_text,
            "combined_dry_mse": float(dry_current[b].detach().cpu()),
            "dry_best_mse": float(dry_best[b].detach().cpu()),
            "combined_dry_delta": float((dry_current[b] - dry_best[b]).detach().cpu()),
            "combined_sensor_mse": float(sensor_current[b].detach().cpu()),
            "sensor_best_mse": float(sensor_best[b].detach().cpu()),
            "combined_sensor_delta": float((sensor_current[b] - sensor_best[b]).detach().cpu()),
            "combined_coord_mean_mm": float(coord_current[b].detach().cpu()),
            "coord_best_mean_mm": float(coord_best[b].detach().cpu()),
            "combined_coord_delta_mm": float((coord_current[b] - coord_best[b]).detach().cpu()),
        })
    return rows


def _summarize_pit_diagnostics(rows: list[dict]) -> dict:
    if not rows:
        return {"n_samples": 0}
    n_samples = len(rows)
    dry_coord = sum(bool(row["dry_vs_coord_conflict"]) for row in rows)
    combined_dry = sum(bool(row["combined_vs_dry_conflict"]) for row in rows)
    combined_coord = sum(bool(row["combined_vs_coord_conflict"]) for row in rows)
    return {
        "n_samples": n_samples,
        "dry_vs_coord_conflicts": dry_coord,
        "dry_vs_coord_conflict_rate": dry_coord / n_samples,
        "combined_vs_dry_conflicts": combined_dry,
        "combined_vs_dry_conflict_rate": combined_dry / n_samples,
        "combined_vs_coord_conflicts": combined_coord,
        "combined_vs_coord_conflict_rate": combined_coord / n_samples,
        "mean_combined_dry_delta": float(np.mean([row["combined_dry_delta"] for row in rows])),
        "mean_combined_coord_delta_mm": float(np.mean([row["combined_coord_delta_mm"] for row in rows])),
        "max_combined_coord_delta_mm": float(np.max([row["combined_coord_delta_mm"] for row in rows])),
    }


def save_separation_plots(candidates: dict[str, list[dict]], output_dir: Path, fs_hz: float) -> None:
    summary_rows = []
    for group, items in candidates.items():
        group_dir = output_dir / group
        for rank, item in enumerate(items, start=1):
            true_y = item["true_wave"]
            pred_y = item["pred_wave"]
            t_ms = np.arange(true_y.shape[-1], dtype=np.float32) / float(fs_hz) * 1000.0
            amp = max(float(np.max(np.abs(true_y))), float(np.max(np.abs(pred_y))), 1.0e-6)
            ylim = (-1.05 * amp, 1.05 * amp)
            stem = _safe_name(
                f"rank{rank:02d}_sample{item['sample_index']:06d}_src{item['source_slot']}_pred{item['matched_pred_slot']}_sisdr{item['si_sdr_db_mean9']:.2f}dB"
            )
            base_title = (
                f"{group} #{rank} sample={item['sample_index']} source={item['source_slot']} "
                f"matched_pred={item['matched_pred_slot']} view={item['plot_view']} "
                f"SI-SDR={item['si_sdr_db_mean9']:.2f} dB"
            )
            true_path = group_dir / f"{stem}_true.png"
            pred_path = group_dir / f"{stem}_pred.png"
            overlay_path = group_dir / f"{stem}_overlay.png"
            _plot_waveform(true_path, t_ms, true_y, base_title + " true source", "Normalized amplitude", ylim)
            _plot_waveform(pred_path, t_ms, pred_y, base_title + " separated prediction", "Normalized amplitude", ylim)
            _plot_overlay(overlay_path, t_ms, true_y, pred_y, base_title + " overlay", ylim)
            summary_rows.append({
                "group": group,
                "rank": rank,
                "sample_index": item["sample_index"],
                "source_slot": item["source_slot"],
                "matched_pred_slot": item["matched_pred_slot"],
                "plot_view": item["plot_view"],
                "plot_sensor": item["plot_sensor"],
                "si_sdr_db_mean9": item["si_sdr_db_mean9"],
                "separation_mse": item["separation_mse"],
                "coord_error_mm": item["coord_error_mm"],
                "true_plot": str(true_path),
                "pred_plot": str(pred_path),
                "overlay_plot": str(overlay_path),
            })
    if summary_rows:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "plot_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    train_args = ckpt["args"]
    dataset_dir = Path(train_args["dataset_dir"])
    ds = SepLocDataset(dataset_dir, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    scale = torch.tensor(coord_scale(), dtype=torch.float32, device=device).view(1, 1, 3)

    rows = []
    pit_diagnostic_rows = []
    sep_mse = []
    dry_mse = []
    coord_errors = []
    scores = []
    sisdr = []
    dry_sisdr = []
    plot_candidates = {"best": [], "worst": []}
    fs_hz = float(ds.metadata.get("fs_hz", 1.0))
    with torch.no_grad():
        sample_index = 0
        eval_bar = tqdm(
            loader,
            desc=f"eval {args.split}",
            unit="batch",
            dynamic_ncols=True,
            ascii=True,
            disable=args.no_progress,
        )
        for batch in eval_bar:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(batch["mixture"])
            dry_weight = float(args.dry_weight if args.dry_weight is not None else train_args.get("dry_weight", 0.0))
            pred_sources, pred_dry_sources, pred_coords_norm, best_perm = align_outputs_to_targets(
                outputs,
                batch,
                separation_weight=float(train_args.get("separation_weight", 1.0)),
                coord_weight=float(train_args.get("coord_weight", 0.2)),
                dry_weight=dry_weight,
            )
            if args.output_pit_diagnostics_csv or args.output_pit_diagnostics_json:
                pit_diagnostic_rows.extend(_pit_diagnostics_for_batch(outputs, batch, best_perm, scale, sample_index))
            true_sources = batch["sources"]
            true_dry_sources = batch["dry_sources"]
            pred_coords_mm = pred_coords_norm * scale
            true_coords_mm = batch["coords_mm"]
            sep_mse_batch = (pred_sources - true_sources).pow(2).mean(dim=(2, 3))
            dry_mse_batch = (pred_dry_sources - true_dry_sources).pow(2).mean(dim=2) if pred_dry_sources is not None else torch.zeros_like(sep_mse_batch)
            dist = torch.linalg.norm(pred_coords_mm - true_coords_mm, dim=2)
            score = gaussian_score(dist, args.gaussian_sigma_mm)
            sdr = si_sdr_db(pred_sources.reshape(-1, pred_sources.shape[-1]), true_sources.reshape(-1, true_sources.shape[-1])).view(pred_sources.shape[0], pred_sources.shape[1], pred_sources.shape[2])
            dry_sdr = si_sdr_db(pred_dry_sources.reshape(-1, pred_dry_sources.shape[-1]), true_dry_sources.reshape(-1, true_dry_sources.shape[-1])).view(pred_dry_sources.shape[0], pred_dry_sources.shape[1]) if pred_dry_sources is not None else torch.zeros_like(sep_mse_batch)
            for b in range(pred_sources.shape[0]):
                for k in range(pred_sources.shape[1]):
                    si_sdr_mean = float(sdr[b, k].mean().cpu())
                    dry_si_sdr_value = float(dry_sdr[b, k].cpu())
                    sep_mse_value = float(sep_mse_batch[b, k].cpu())
                    dry_mse_value = float(dry_mse_batch[b, k].cpu())
                    coord_error_value = float(dist[b, k].cpu())
                    rows.append({
                        "sample_index": sample_index + b,
                        "source_slot": k,
                        "matched_pred_slot": int(best_perm[b, k].cpu()),
                        "true_x_mm": float(true_coords_mm[b, k, 0].cpu()),
                        "true_y_mm": float(true_coords_mm[b, k, 1].cpu()),
                        "true_z_mm": float(true_coords_mm[b, k, 2].cpu()),
                        "pred_x_mm": float(pred_coords_mm[b, k, 0].cpu()),
                        "pred_y_mm": float(pred_coords_mm[b, k, 1].cpu()),
                        "pred_z_mm": float(pred_coords_mm[b, k, 2].cpu()),
                        "coord_error_mm": coord_error_value,
                        "gaussian_score": float(score[b, k].cpu()),
                        "separation_mse": sep_mse_value,
                        "si_sdr_db_mean9": si_sdr_mean,
                        "dry_mse": dry_mse_value,
                        "dry_si_sdr_db": dry_si_sdr_value,
                    })
                    if args.save_separation_plots:
                        if args.plot_target == "dry":
                            true_wave = true_dry_sources[b, k].detach().cpu().numpy().copy()
                            pred_wave = pred_dry_sources[b, k].detach().cpu().numpy().copy()
                            rank_score = dry_si_sdr_value
                            plot_view = "dry"
                        else:
                            true_wave = select_plot_wave(true_sources[b, k], args.plot_view, args.plot_sensor)
                            pred_wave = select_plot_wave(pred_sources[b, k], args.plot_view, args.plot_sensor)
                            rank_score = si_sdr_mean
                            plot_view = args.plot_view
                        candidate = {
                            "sample_index": sample_index + b,
                            "source_slot": k,
                            "matched_pred_slot": int(best_perm[b, k].cpu()),
                            "plot_view": plot_view,
                            "plot_target": args.plot_target,
                            "plot_sensor": args.plot_sensor,
                            "si_sdr_db_mean9": rank_score,
                            "separation_mse": dry_mse_value if args.plot_target == "dry" else sep_mse_value,
                            "coord_error_mm": coord_error_value,
                            "true_wave": true_wave,
                            "pred_wave": pred_wave,
                        }
                        _keep_candidate(plot_candidates["best"], candidate, args.num_separation_plots, best=True)
                        _keep_candidate(plot_candidates["worst"], candidate, args.num_separation_plots, best=False)
            sample_index += pred_sources.shape[0]
            sep_mse.append(sep_mse_batch.detach().cpu().numpy())
            dry_mse.append(dry_mse_batch.detach().cpu().numpy())
            coord_errors.append(dist.detach().cpu().numpy())
            scores.append(score.detach().cpu().numpy())
            sisdr.append(sdr.detach().cpu().numpy())
            dry_sisdr.append(dry_sdr.detach().cpu().numpy())
            eval_bar.set_postfix(
                sep=f"{float(sep_mse_batch.mean().cpu()):.4g}",
                dry=f"{float(dry_mse_batch.mean().cpu()):.4g}",
                coord_mm=f"{float(dist.mean().cpu()):.4g}",
                score=f"{float(score.mean().cpu()):.4g}",
            )

    sep_mse_arr = np.concatenate(sep_mse).reshape(-1)
    dry_mse_arr = np.concatenate(dry_mse).reshape(-1)
    coord_arr = np.concatenate(coord_errors).reshape(-1)
    score_arr = np.concatenate(scores).reshape(-1)
    sisdr_arr = np.concatenate(sisdr).reshape(-1)
    dry_sisdr_arr = np.concatenate(dry_sisdr).reshape(-1)
    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "n_source_instances": int(coord_arr.size),
        "separation_mse_mean": float(sep_mse_arr.mean()),
        "si_sdr_db_mean": float(sisdr_arr.mean()),
        "dry_mse_mean": float(dry_mse_arr.mean()),
        "dry_si_sdr_db_mean": float(dry_sisdr_arr.mean()),
        "coord_error_mm_mean": float(coord_arr.mean()),
        "coord_error_mm_median": float(np.median(coord_arr)),
        "coord_error_mm_p90": float(np.percentile(coord_arr, 90)),
        "gaussian_score_mean": float(score_arr.mean()),
        "gaussian_score_median": float(np.median(score_arr)),
    }
    if args.save_separation_plots:
        save_separation_plots(plot_candidates, args.save_separation_plots, fs_hz)
        result["separation_plot_dir"] = str(args.save_separation_plots)
        result["num_best_separation_plots"] = len(plot_candidates["best"])
        result["num_worst_separation_plots"] = len(plot_candidates["worst"])
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    if args.output_pit_diagnostics_csv:
        args.output_pit_diagnostics_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_pit_diagnostics_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pit_diagnostic_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pit_diagnostic_rows)
    if args.output_pit_diagnostics_json:
        args.output_pit_diagnostics_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_pit_diagnostics_json.write_text(
            json.dumps(_summarize_pit_diagnostics(pit_diagnostic_rows), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
