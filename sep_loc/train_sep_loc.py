from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from separation_localization.data import SepLocDataset
from separation_localization.losses import separation_localization_loss
from separation_localization.model import build_sep_loc_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the final Conv-TasNet + DPRNN sep-loc model.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize from an existing best.pt.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--encoder-dim", type=int, default=128)
    parser.add_argument("--encoder-kernel", type=int, default=32)
    parser.add_argument("--encoder-stride", type=int, default=16)
    parser.add_argument("--dprnn-chunk-size", type=int, default=64)
    parser.add_argument("--dprnn-hop-size", type=int, default=32)
    parser.add_argument("--mask-nonlinear", choices=["sigmoid", "relu"], default="sigmoid")
    parser.add_argument("--no-detach-loc-backbone", action="store_true", help="Allow coordinate loss to update the separation backbone.")
    parser.add_argument("--separation-weight", type=float, default=1.0)
    parser.add_argument("--dry-weight", type=float, default=1.0)
    parser.add_argument("--coord-weight", type=float, default=0.4)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=1.0e-5)
    parser.add_argument("--log-every", type=int, default=0, help="Print batch logs every N steps; 0 disables.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def serialize_args(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, args: argparse.Namespace, device: torch.device, desc: str) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "separation": 0.0, "dry": 0.0, "coord": 0.0}
    count = 0
    iterator = tqdm(
        loader,
        desc=desc,
        unit="batch",
        leave=False,
        dynamic_ncols=True,
        ascii=True,
        disable=args.no_progress,
    )
    for batch in iterator:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(batch["mixture"])
        loss, metrics = separation_localization_loss(
            outputs,
            batch,
            args.separation_weight,
            args.coord_weight,
            args.dry_weight,
        )
        sums["loss"] += float(loss.cpu())
        for key in ("separation", "dry", "coord"):
            sums[key] += float(metrics[key])
        count += 1
        iterator.set_postfix(
            loss=f"{sums['loss'] / count:.4g}",
            sep=f"{sums['separation'] / count:.4g}",
            dry=f"{sums['dry'] / count:.4g}",
            coord=f"{sums['coord'] / count:.4g}",
        )
    return {key: value / max(count, 1) for key, value in sums.items()}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SepLocDataset(args.dataset_dir, "train")
    val_ds = SepLocDataset(args.dataset_dir, "val")
    if train_ds.n_sources != val_ds.n_sources:
        raise ValueError(f"Train/val source count mismatch: {train_ds.n_sources} vs {val_ds.n_sources}")
    if not train_ds.has_dry_sources or not val_ds.has_dry_sources:
        raise ValueError("Dataset must contain dry_sources for the final sep-loc model.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda" and args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    model_config = {
        "architecture": "conv_tasnet_dprnn",
        "n_sources": train_ds.n_sources,
        "hidden": args.hidden,
        "depth": args.depth,
        "dropout": args.dropout,
        "encoder_dim": args.encoder_dim,
        "encoder_kernel": args.encoder_kernel,
        "encoder_stride": args.encoder_stride,
        "dprnn_chunk_size": args.dprnn_chunk_size,
        "dprnn_hop_size": args.dprnn_hop_size,
        "mask_nonlinear": args.mask_nonlinear,
        "detach_loc_backbone": not args.no_detach_loc_backbone,
        "predict_dry_sources": True,
    }
    print(
        f"[device] using {device} train={len(train_ds)} val={len(val_ds)} "
        f"model=ConvTasNet+DPRNN n_sources={train_ds.n_sources}",
        flush=True,
    )
    model = build_sep_loc_model(
        n_sources=train_ds.n_sources,
        hidden=args.hidden,
        depth=args.depth,
        dropout=args.dropout,
        encoder_dim=args.encoder_dim,
        encoder_kernel=args.encoder_kernel,
        encoder_stride=args.encoder_stride,
        dprnn_chunk_size=args.dprnn_chunk_size,
        dprnn_hop_size=args.dprnn_hop_size,
        mask_nonlinear=args.mask_nonlinear,
        detach_loc_backbone=not args.no_detach_loc_backbone,
    ).to(device)
    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state"], strict=True)
        print(f"[init] loaded {args.init_checkpoint}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "separation": 0.0, "dry": 0.0, "coord": 0.0}
        steps = 0
        train_bar = tqdm(
            train_loader,
            desc=f"epoch {epoch:03d}/{args.epochs:03d}",
            unit="batch",
            leave=True,
            dynamic_ncols=True,
            ascii=True,
            disable=args.no_progress,
        )
        for batch in train_bar:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["mixture"])
            loss, metrics = separation_localization_loss(
                outputs,
                batch,
                args.separation_weight,
                args.coord_weight,
                args.dry_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums["loss"] += float(loss.detach().cpu())
            for key in ("separation", "dry", "coord"):
                sums[key] += float(metrics[key])
            steps += 1
            train_bar.set_postfix(
                loss=f"{sums['loss'] / steps:.4g}",
                sep=f"{sums['separation'] / steps:.4g}",
                dry=f"{sums['dry'] / steps:.4g}",
                coord=f"{sums['coord'] / steps:.4g}",
            )
            if args.log_every > 0 and (steps == 1 or steps % args.log_every == 0 or steps == len(train_loader)):
                print(
                    json.dumps(
                        {
                            "event": "train_step",
                            "epoch": epoch,
                            "step": steps,
                            "total_steps": len(train_loader),
                            "loss": sums["loss"] / steps,
                            "separation": sums["separation"] / steps,
                            "dry": sums["dry"] / steps,
                            "coord": sums["coord"] / steps,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        scheduler.step()
        train_metrics = {f"train_{key}": value / max(steps, 1) for key, value in sums.items()}
        val_metrics = {
            f"val_{key}": value
            for key, value in evaluate(model, val_loader, args, device, desc=f"val {epoch:03d}/{args.epochs:03d}").items()
        }
        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], **train_metrics, **val_metrics}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        print(
            f"[epoch {epoch:04d}] train_loss={row['train_loss']:.6g} "
            f"val_loss={row['val_loss']:.6g} val_sep={row['val_separation']:.6g} "
            f"val_dry={row['val_dry']:.6g} val_coord={row['val_coord']:.6g} lr={row['lr']:.3g}",
            flush=True,
        )
        if row["val_loss"] < best_val - args.min_delta:
            best_val = row["val_loss"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": serialize_args(args),
                    "metadata": train_ds.metadata,
                    "model_config": model_config,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                },
                args.output_dir / "best.pt",
            )
            print(f"[best] epoch={best_epoch} val_loss={best_val:.6g} saved={args.output_dir / 'best.pt'}", flush=True)
        else:
            bad_epochs += 1
        if args.patience > 0 and bad_epochs >= args.patience:
            print(json.dumps({"event": "early_stopping", "epoch": epoch, "best_val_loss": best_val}, ensure_ascii=False), flush=True)
            break

    (args.output_dir / "history.json").write_text(
        json.dumps({"best_epoch": best_epoch, "best_val_loss": best_val, "epochs": history}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
