# Bowel Sound Separation and Localization

This repository contains a compact, interview-friendly version of a multi-source bowel sound separation and localization project.

The task is to recover multiple source waveforms and estimate their 3D source coordinates from 9-channel mixed body-surface sensor signals.

## Highlights

- Simulates multi-channel bowel sound mixtures from physiological source waveforms.
- Uses an MLP acoustic surrogate to predict source-to-sensor frequency responses.
- Trains the final end-to-end Conv-TasNet + DPRNN model for waveform separation and 3D coordinate regression.
- Uses PIT-style matching to handle output permutation ambiguity.
- Provides unified training, evaluation, CSV export, and visualization utilities.

## Best Short-Time Result

Three-source short-time mixed test set:

| Model | Mean Coord Error | Median Coord Error | P90 Coord Error | SI-SDR | Dry SI-SDR |
|---|---:|---:|---:|---:|---:|
| Conv-TasNet + DPRNN | 12.30 mm | 7.99 mm | 23.51 mm | 11.78 dB | 13.06 dB |

The full metrics are stored in `results/short_mixed_n3_metrics.json`.

## Acoustic Surrogate Result

The dataset builder uses an MLP surrogate to predict the complex frequency response from a source coordinate to the 9 body-surface sensors.

Best surrogate configuration:

```text
architecture: source_sensor_coord_decoder
feature group: source_raw
training run: coord_decoder9_source_raw_no_cavity_lr3e4_e150
```

Held-out target-9 sensor metrics:

| Metric | Value |
|---|---:|
| Complex relative error | 2.01% |
| Abs relative error | 1.52% |
| Log-amplitude RMSE | 0.0385 |
| Phase MAE | 0.0150 rad |

The MLP code is under `mlp/`, and the full metrics are stored in `results/mlp_coord_decoder9_test_metrics.json`.

## Repository Layout

```text
sep_loc/
  train_sep_loc.py                 # Train the final Conv-TasNet + DPRNN sep-loc model
  evaluate_sep_loc.py              # Evaluate checkpoints
  separation_localization/
    data.py
    model.py                       # Final Conv-TasNet + DPRNN model
    losses.py                      # PIT and multi-task losses
    simulation.py                  # Signal propagation helpers
  scripts/
    analyze_sep_loc_errors.py
    visualize_sep_loc_sample.py

sep_loc_dataset_builder/
  build_sep_loc_dataset.py         # Selected dataset construction pipeline
  mlp_transfer.py                  # MLP acoustic surrogate interface
  examples/
    source_signals_literature_mixed_0p4s/
      literature_mixed_bowel_source_0000.csv
      metadata_preview.csv
      episodes_preview.csv
      components_preview.csv
  scripts/
    generate_literature_mixed_bowel_sources.py
    check_bowel_signal_band.py
    demo_build_one_sample.py
    predict_mlp_transfer.py
  config/
    source_library_base254_support_10k.csv

mlp/
  train_multi_sensor.py             # Train the 9-sensor acoustic surrogate
  evaluate_multi_sensor.py          # Evaluate the surrogate
  predict.py
  examples/
    9sensors/9sensors_1.csv         # Representative COMSOL-exported MLP training sample
  mlp_acoustics/
    config.py
    data.py
    model.py
    losses.py
    multi_sensor.py
    physics.py

examples/
  tiny_short_dataset/              # Tiny example only, not the full dataset

results/
  short_mixed_n3_metrics.json
  short_mixed_n3_summary.md
```

## Tiny Example

`examples/tiny_short_dataset` contains only 3 samples for checking file format and script wiring. It is not intended for meaningful model training.

Full datasets and trained checkpoints are not included because they are large experiment artifacts.

Representative raw inputs are included:

- `mlp/examples/9sensors/9sensors_1.csv`: one COMSOL-exported acoustic transfer file used by the MLP surrogate.
- `sep_loc_dataset_builder/examples/source_signals_literature_mixed_0p4s/`: three generated dry bowel sound source waveforms and preview metadata.

## Train the Best Model

After generating a full short mixed dataset, train the best-performing architecture:

```bash
cd sep_loc

python -u train_sep_loc.py \
  --dataset-dir ../sep_loc_dataset_builder/runs/sep_loc_dataset_short_mixed_n3 \
  --output-dir runs/sep_loc_tasnet_dprnn_short_mixed_n3 \
  --epochs 300 \
  --batch-size 8 \
  --num-workers 4 \
  --hidden 128 \
  --depth 8 \
  --lr 3e-4 \
  --separation-weight 1 \
  --dry-weight 1 \
  --coord-weight 0.4 \
  --patience 30 \
  --min-delta 1e-5 \
  --no-progress
```

## Evaluate

```bash
cd sep_loc

python -u evaluate_sep_loc.py \
  --checkpoint runs/sep_loc_tasnet_dprnn_short_mixed_n3/best.pt \
  --split test \
  --batch-size 8 \
  --output-json runs/sep_loc_tasnet_dprnn_short_mixed_n3/test_metrics.json \
  --output-csv runs/sep_loc_tasnet_dprnn_short_mixed_n3/test_predictions.csv
```

## Dataset Construction

The selected construction route is in `sep_loc_dataset_builder`:

1. Generate physiological bowel sound waveforms.
2. Randomly sample source positions from the 10k source-point library.
3. Predict each source-to-9-sensor transfer response with the MLP surrogate.
4. Apply source delay/gain and synthesize the 9-channel mixture.
5. Save `mixture`, per-source sensor contributions, dry sources, coordinates, delays, and gains.

See `sep_loc_dataset_builder/README.md` for detailed commands.

## Notes

- Trained weights (`*.pt`) and full datasets are intentionally excluded.
- The tiny example dataset is only for structure inspection.
- The reported metrics come from a larger three-source short-time dataset.
