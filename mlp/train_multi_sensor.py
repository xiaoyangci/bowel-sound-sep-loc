from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mlp_acoustics.config import AcousticConfig, config_from_args
from mlp_acoustics.data import list_source_files, split_manifest, split_source_files
from mlp_acoustics.multi_sensor import (
    MULTI_FEATURE_GROUPS,
    MultiSensorAcousticNet,
    MultiSensorDataset,
    SourceSensorCoordinateDecoderNet,
    SourceSensorDecoderNet,
    collate_multi_sensor_batches,
    fit_multi_feature_normalizer,
    fit_multi_output_normalizer,
    multi_acoustic_loss,
)


def serialize_config(cfg: AcousticConfig) -> dict:
    out = {}
    for key, value in cfg.__dict__.items():
        if key == "materials":
            out[key] = {name: mat.__dict__ for name, mat in value.items()}
        elif isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a joint target9 multi-output acoustic surrogate.")
    parser.add_argument("--data-root", type=Path, dest="data_root")
    parser.add_argument("--sensor-set", dest="sensor_set")
    parser.add_argument("--output-dir", type=Path, dest="output_dir")
    parser.add_argument("--split-policy", choices=["group_stratified", "from_file", "file_random"], dest="split_policy")
    parser.add_argument("--source-split-file", type=Path, dest="source_split_file")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-ratio", type=float, dest="train_ratio")
    parser.add_argument("--val-ratio", type=float, dest="val_ratio")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-sources", type=int, dest="batch_sources")
    parser.add_argument("--num-workers", type=int, dest="num_workers")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--complex-weight", type=float, dest="complex_weight")
    parser.add_argument("--log-abs-weight", type=float, dest="log_abs_weight")
    parser.add_argument("--phase-weight", type=float, dest="phase_weight")
    parser.add_argument("--max-train-sources", type=int, dest="max_train_sources")
    parser.add_argument("--patience", type=int)
    parser.add_argument("--min-delta", type=float, dest="min_delta")
    parser.add_argument("--hidden-dim", type=int, dest="hidden_dim")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--fourier-bands", type=int, dest="fourier_bands")
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--standardize-features", action="store_true", default=None, dest="standardize_features")
    parser.add_argument("--multi-feature-group", choices=sorted(MULTI_FEATURE_GROUPS), default="source_geom")
    parser.add_argument(
        "--architecture",
        choices=["joint_mlp", "source_sensor_decoder", "source_sensor_coord_decoder"],
        default="joint_mlp",
        help=(
            "joint_mlp predicts all sensors from one vector; source_sensor_decoder uses source encoder plus "
            "learned sensor tokens; source_sensor_coord_decoder decodes each sensor from its physical coordinate."
        ),
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def forward_model(model, batch: dict[str, torch.Tensor], architecture: str) -> torch.Tensor:
    if architecture == "source_sensor_coord_decoder":
        return model(batch["features"], batch["sensor_coords"])
    return model(batch["features"])


@torch.no_grad()
def evaluate(model, loader, normalizer, cfg, device, architecture: str) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "complex": 0.0, "log_abs": 0.0, "phase": 0.0}
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        pred = forward_model(model, batch, architecture)
        loss, metrics = multi_acoustic_loss(pred, batch["target"], normalizer, cfg)
        sums["loss"] += float(loss.cpu())
        for key, value in metrics.items():
            sums[key] += value
        count += 1
    return {key: value / max(count, 1) for key, value in sums.items()}


def main() -> None:
    args = parse_args()
    cfg = config_from_args(args)
    multi_feature_group = args.multi_feature_group
    architecture = args.architecture
    seed_everything(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    history_jsonl = cfg.output_dir / "history.jsonl"
    if history_jsonl.exists():
        history_jsonl.unlink()

    files = list_source_files(cfg)
    train_files, val_files, test_files = split_source_files(files, cfg)
    normalizer = fit_multi_output_normalizer(train_files, multi_feature_group)
    feature_normalizer = fit_multi_feature_normalizer(train_files, multi_feature_group, cfg.standardize_features)
    normalizer.save(cfg.output_dir / "normalizer.json")
    feature_normalizer.save(cfg.output_dir / "feature_normalizer.json")

    manifest = split_manifest(files, cfg, train_files, val_files, test_files)
    (cfg.output_dir / "split.json").write_text(json.dumps({
        **manifest,
        "train": [path.name for path in train_files],
        "val": [path.name for path in val_files],
        "test": [path.name for path in test_files],
    }, indent=2), encoding="utf-8")

    train_ds = MultiSensorDataset(train_files, multi_feature_group, normalizer, feature_normalizer)
    val_ds = MultiSensorDataset(val_files, multi_feature_group, normalizer, feature_normalizer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda" and cfg.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_sources,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_multi_sensor_batches,
        pin_memory=pin_memory,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_sources,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_multi_sensor_batches,
        pin_memory=pin_memory,
        persistent_workers=cfg.num_workers > 0,
    )
    feature_dim = len(feature_normalizer.x_mean or []) if feature_normalizer.enabled else train_ds[0]["features"].shape[1]
    if architecture == "joint_mlp":
        model = MultiSensorAcousticNet(cfg, feature_dim=feature_dim).to(device)
    elif architecture == "source_sensor_decoder":
        model = SourceSensorDecoderNet(cfg, feature_dim=feature_dim).to(device)
    elif architecture == "source_sensor_coord_decoder":
        model = SourceSensorCoordinateDecoderNet(cfg, feature_dim=feature_dim).to(device)
    else:
        raise ValueError(f"Unknown architecture={architecture!r}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    print(
        f"[device] using {device} num_workers={cfg.num_workers} pin_memory={pin_memory}",
        flush=True,
    )
    print(
        f"[multi] architecture={architecture} feature_group={multi_feature_group} feature_dim={feature_dim} output_dim=9x2",
        flush=True,
    )

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "complex": 0.0, "log_abs": 0.0, "phase": 0.0}
        steps = 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            pred = forward_model(model, batch, architecture)
            loss, metrics = multi_acoustic_loss(pred, batch["target"], normalizer, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            sums["loss"] += float(loss.detach().cpu())
            for key, value in metrics.items():
                sums[key] += value
            steps += 1

        scheduler.step()
        train_metrics = {f"train_{key}": value / max(steps, 1) for key, value in sums.items()}
        val_metrics = {
            f"val_{key}": value
            for key, value in evaluate(model, val_loader, normalizer, cfg, device, architecture).items()
        }
        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "model_type": "multi_sensor_target9",
            "architecture": architecture,
            "multi_feature_group": multi_feature_group,
            "standardize_features": cfg.standardize_features,
            "complex_weight": cfg.complex_weight,
            "log_abs_weight": cfg.log_abs_weight,
            "phase_weight": cfg.phase_weight,
            **train_metrics,
            **val_metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        print(
            f"[epoch {epoch:04d}] train_loss={row['train_loss']:.6g} "
            f"val_loss={row['val_loss']:.6g} val_complex={row['val_complex']:.6g} "
            f"val_log_abs={row['val_log_abs']:.6g} val_phase={row['val_phase']:.6g} "
            f"lr={row['lr']:.3g}",
            flush=True,
        )
        with history_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        improved = val_metrics["val_loss"] < best_val - cfg.min_delta
        if improved:
            best_val = val_metrics["val_loss"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "config": serialize_config(cfg),
                "multi_feature_group": multi_feature_group,
                "architecture": architecture,
                "normalizer": normalizer.__dict__,
                "feature_normalizer": feature_normalizer.__dict__,
                "feature_dim": feature_dim,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "selection_metric": "val_loss",
                "model_type": "multi_sensor_target9",
            }, cfg.output_dir / "best.pt")
            print(f"[best] epoch={best_epoch} val_loss={best_val:.6g} saved={cfg.output_dir / 'best.pt'}", flush=True)
        else:
            bad_epochs += 1

        if cfg.patience > 0 and bad_epochs >= cfg.patience:
            print(json.dumps({
                "event": "early_stopping",
                "epoch": epoch,
                "best_val_loss": best_val,
                "patience": cfg.patience,
                "min_delta": cfg.min_delta,
            }, ensure_ascii=False), flush=True)
            break

        (cfg.output_dir / "history.json").write_text(json.dumps({
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "selection_metric": "val_loss",
            "epochs": history,
        }, indent=2), encoding="utf-8")

    (cfg.output_dir / "history.json").write_text(json.dumps({
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "selection_metric": "val_loss",
        "epochs": history,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
