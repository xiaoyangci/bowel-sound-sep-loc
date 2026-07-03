#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mlp_transfer import MlpTransferPredictor, write_transfer_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a target9 transfer-function CSV for one arbitrary source point with the MLP surrogate.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--template-csv", type=Path, default=PROJECT_ROOT.parent / "mlp" / "data" / "9sensors" / "9sensors_1.csv")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--xs-mm", type=float)
    parser.add_argument("--ys-mm", type=float)
    parser.add_argument("--zs-mm", type=float)
    parser.add_argument("--source-library", type=Path, default=PROJECT_ROOT / "config" / "source_library_base254_support_10k.csv")
    parser.add_argument("--source-row", type=int, help="1-based row index in --source-library. Used if xs/ys/zs are not all provided.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def read_source_row(path: Path, row_index: int) -> tuple[float, float, float]:
    if row_index <= 0:
        raise ValueError("--source-row is 1-based and must be positive")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for idx, row in enumerate(reader, start=1):
            if idx == row_index:
                return float(row[0]), float(row[1]), float(row[2])
    raise IndexError(f"--source-row {row_index} exceeds rows in {path}")


def main() -> None:
    args = parse_args()
    if args.xs_mm is not None and args.ys_mm is not None and args.zs_mm is not None:
        coord = (args.xs_mm, args.ys_mm, args.zs_mm)
    elif args.source_row is not None:
        coord = read_source_row(args.source_library, args.source_row)
    else:
        raise ValueError("Provide either --xs-mm/--ys-mm/--zs-mm or --source-row")

    predictor = MlpTransferPredictor(args.checkpoint, args.template_csv, batch_size=args.batch_size, device=args.device)
    freqs, h, coord_arr = predictor.predict(*coord)
    write_transfer_csv(args.output_csv, freqs, h, coord_arr, args.template_csv)
    print(f"saved: {args.output_csv}")
    print(f"coord_mm: {coord_arr.tolist()}")
    print(f"freq_hz: {float(freqs.min())}..{float(freqs.max())}, n={len(freqs)}")


if __name__ == "__main__":
    main()
