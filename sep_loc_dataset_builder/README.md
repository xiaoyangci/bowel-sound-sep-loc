# Sep-Loc Dataset Builder

This folder contains the only selected dataset construction route for the
bowel sound separation-localization project.

## Selected Route

1. Generate mixed-timeline bowel sound source waveforms from the Du et al. IWC
   model.
2. Randomly select 3 source waveforms and 3 source points from the 10k position
   library.
3. Use the trained MLP acoustic surrogate to predict each selected source
   point's 9-sensor transfer function.
4. Plan each source's acquisition-window delay and gain before placement.
5. Propagate each dry source through its transfer function and sum the 9-sensor
   contributions.

The older single-type, diverse augmentation, fixed-match, long-time event, and
rare-region reweighting experiments are not included in this GitHub version.

## Active Files

- `build_sep_loc_dataset.py`: selected short-time mixed dataset builder.
- `mlp_transfer.py`: MLP surrogate interface for predicting 9-sensor transfer
  functions.
- `scripts/generate_literature_mixed_bowel_sources.py`: generate 0.4 s
  mixed-timeline source waveform libraries.
- `scripts/demo_build_one_sample.py`: run the complete construction pipeline
  once and save representative intermediate results.
- `scripts/check_bowel_signal_band.py`: check whether generated sources are
  concentrated in the target frequency band.
- `scripts/predict_mlp_transfer.py`: inspect one predicted transfer function.
- `config/source_library_base254_support_10k.csv`: selected 10k source point
  library.

## Source Signal Principle

The basic bowel sound component is generated from the Du et al. IWC model:

```text
bowel sound = sum of IWC components + N(t)
IWC = envelope-modulated sinusoidal wall vibration
```

A complete source waveform is not forced to be one pure SB/MB/CRS/HS class.
Instead, one waveform is a mixed timeline of several IWC-constrained episodes,
such as `SB+MB+CRS`. Diversity comes from physiologic parameters including
`CQ`, `CIT`, `PI/pm`, and `f_iwc`.

Generated mixed signals are FFT band-limited to `50-1200 Hz` by default.

## Generate Source Libraries

Local lightweight version:

```bash
python -u scripts/generate_literature_mixed_bowel_sources.py \
  --output-dir data/source_signals_literature_mixed_0p4s_500 \
  --num-signals 500 \
  --duration-s 0.4 \
  --min-episodes 1 \
  --max-episodes 3 \
  --seed 2026 \
  --save-preview-plots \
  --preview-count 24
```

Server full version: change `--num-signals 500` to `--num-signals 2000` and
output to a matching `..._2000` directory.

## Demo Full Construction

Short source demo:

```bash
python -u scripts/demo_build_one_sample.py \
  --output-dir ../sep_loc/runs/dataset_build_demo_short_mixed_n3 \
  --signal-dir data/source_signals_literature_mixed_0p4s_500 \
  --n-sources 3 \
  --seed 2026 \
  --max-delay-ms 100
```

Each demo writes:

- `00_selected_sources.csv`: selected source points, source files, delay, gain.
- `01_original_waveforms.png`: dry source waveforms after planned delay.
- `02_selected_positions.png`: 3 selected source points and 9 sensors.
- `03_predicted_transfer_functions.png`: MLP-predicted transfer functions.
- `04_9sensor_mixture.png`: final 9-sensor observed mixture.
- `05_demo_sample.npz`: arrays for the constructed sample.
- `metadata.json`: construction parameters.

## Build Training Dataset

Short mixed dataset:

```bash
python -u build_sep_loc_dataset.py \
  --output-dir ../sep_loc/runs/sep_loc_dataset_short_mixed_n3 \
  --randomize-each-sample \
  --sources-per-sample 3 \
  --signal-dir data/source_signals_literature_mixed_0p4s_500 \
  --source-points config/source_library_base254_support_10k.csv \
  --transfer-source mlp \
  --mlp-checkpoint ../mlp/runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/best.pt \
  --mlp-template-csv ../mlp/data/9sensors/9sensors_1.csv \
  --n-train 5000 \
  --n-val 600 \
  --n-test 600 \
  --window-duration-ms 500 \
  --max-delay-ms 100 \
  --seed 2026
```

`--window-duration-ms` should be at least source duration plus
`--max-delay-ms`, otherwise the delayed tail will be truncated.

Output fields include:

- `mixture`: model input, shape `[9, T]`.
- `sources`: each propagated 9-sensor source contribution, shape `[N, 9, T]`.
- `dry_sources`: dry waveform after planned delay and gain, shape `[N, T]`.
- `coords_mm`: source coordinates, shape `[N, 3]`.
- `delays`: planned source delays in samples.
- `gains`: planned source gains.

## Delay Policy

The delay is planned at sample construction time before source placement. The
same delay is used for:

- dry-source visualization,
- `dry_sources` targets,
- propagated 9-sensor source contributions.

The transfer function still models acoustic propagation from source point to
sensor. The planned delay models when that source starts inside the acquisition
window.
