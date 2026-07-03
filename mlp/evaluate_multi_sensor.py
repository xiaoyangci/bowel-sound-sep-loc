from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mlp_acoustics.config import AcousticConfig, Material
from mlp_acoustics.data import list_source_files, source_id_from_path, split_source_files
from mlp_acoustics.multi_sensor import (
    MultiFeatureNormalizer,
    MultiOutputNormalizer,
    MultiSensorAcousticNet,
    MultiSensorDataset,
    SourceSensorCoordinateDecoderNet,
    SourceSensorDecoderNet,
    collate_multi_sensor_batches,
    empty_multi_stats,
    finalize_multi_stats,
    update_multi_stats,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a joint target9 multi-output acoustic surrogate.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--batch-sources", type=int, default=1)
    return parser.parse_args()


def load_config(payload: dict) -> AcousticConfig:
    cfg = AcousticConfig()
    for key, value in payload.items():
        if key == "materials":
            cfg.materials = {name: Material(**mat) for name, mat in value.items()}
        elif key in {"data_root", "output_dir", "source_split_file"} and value is not None:
            setattr(cfg, key, Path(value))
        elif hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def forward_model(model, batch: dict[str, torch.Tensor], architecture: str) -> torch.Tensor:
    if architecture == "source_sensor_coord_decoder":
        return model(batch["features"], batch["sensor_coords"])
    return model(batch["features"])


def evaluate_split(
    model: torch.nn.Module,
    files: list[Path],
    feature_group: str,
    architecture: str,
    normalizer: MultiOutputNormalizer,
    feature_normalizer: MultiFeatureNormalizer,
    batch_sources: int,
    device: torch.device,
    desc: str,
) -> dict:
    dataset = MultiSensorDataset(files, feature_group, normalizer, feature_normalizer)
    loader = DataLoader(
        dataset,
        batch_size=batch_sources,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_multi_sensor_batches,
    )
    stats = empty_multi_stats()
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, unit="batch"):
            target = batch["target_physical"].to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            pred = normalizer.decode_y(forward_model(model, batch, architecture))
            update_multi_stats(stats, pred, target)
    metrics = finalize_multi_stats(stats)
    return {
        "n_files": len(files),
        "source_ids": [source_id_from_path(path) for path in files],
        "metrics": {
            "target9": metrics,
            "all_points": metrics,
        },
    }


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = load_config(ckpt.get("config", {}))
    feature_group = ckpt.get("multi_feature_group", "source_geom")
    architecture = ckpt.get("architecture", "joint_mlp")
    normalizer = MultiOutputNormalizer(**ckpt["normalizer"])
    feature_normalizer = MultiFeatureNormalizer(**ckpt.get("feature_normalizer", {"enabled": False}))
    feature_dim = int(ckpt.get("feature_dim") or len(feature_normalizer.x_mean or []))
    if feature_dim <= 0:
        raise ValueError("Checkpoint does not contain feature_dim and feature normalizer is unavailable")

    if architecture == "joint_mlp":
        model = MultiSensorAcousticNet(cfg, feature_dim=feature_dim)
    elif architecture == "source_sensor_decoder":
        model = SourceSensorDecoderNet(cfg, feature_dim=feature_dim)
    elif architecture == "source_sensor_coord_decoder":
        model = SourceSensorCoordinateDecoderNet(cfg, feature_dim=feature_dim)
    else:
        raise ValueError(f"Unknown checkpoint architecture={architecture!r}")
    model.load_state_dict(ckpt["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    files = list_source_files(cfg)
    train_files, val_files, test_files = split_source_files(files, cfg)
    splits = {"train": train_files, "val": val_files, "test": test_files}
    selected = splits if args.split == "all" else {args.split: splits[args.split]}
    results = {
        "checkpoint": str(args.checkpoint),
        "model_type": ckpt.get("model_type", "multi_sensor_target9"),
        "architecture": architecture,
        "multi_feature_group": feature_group,
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "selection_metric": ckpt.get("selection_metric", "val_loss"),
        "splits": {},
    }
    for split, split_files in selected.items():
        print(f"[evaluate] split={split} files={len(split_files)}", flush=True)
        results["splits"][split] = evaluate_split(
            model,
            split_files,
            feature_group,
            architecture,
            normalizer,
            feature_normalizer,
            args.batch_sources,
            device,
            desc=f"eval {split}",
        )

    text = json.dumps(results, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
