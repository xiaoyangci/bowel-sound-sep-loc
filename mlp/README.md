# MLP Acoustic Surrogate

This module predicts the complex frequency response from a candidate bowel
sound source point to the 9 body-surface sensors. The sep-loc dataset builder
uses this surrogate instead of storing transfer functions for every point in
the 10k source-position library.

## Final Configuration

```text
architecture: source_sensor_coord_decoder
feature group: source_raw
run name: coord_decoder9_source_raw_no_cavity_lr3e4_e150
```

The model takes source coordinates, sensor coordinates, and frequency-related
features, then predicts real and imaginary acoustic pressure for the 9 target
sensors.

## Main Commands

Train:

```bash
python -u train_multi_sensor.py \
  --data-dir data/9sensors \
  --output-dir runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150 \
  --architecture source_sensor_coord_decoder \
  --feature-group source_raw \
  --lr 3e-4 \
  --epochs 150
```

Evaluate:

```bash
python -u evaluate_multi_sensor.py \
  --checkpoint runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/best.pt \
  --split test \
  --output-json runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/test_metrics.json
```

Predict one source-point transfer response:

```bash
python -u predict.py \
  --checkpoint runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/best.pt \
  --input-csv examples/9sensors/9sensors_1.csv \
  --output-csv runs/pred_9sensors_1.csv
```

## Files

- `train_multi_sensor.py`: train the 9-sensor acoustic surrogate.
- `evaluate_multi_sensor.py`: compute held-out complex/amplitude/phase metrics.
- `predict.py`: predict transfer responses for a CSV template.
- `examples/9sensors/9sensors_1.csv`: one representative COMSOL-exported sample.
- `mlp_acoustics/`: model, data loading, loss, and physics helper code.

Full COMSOL-exported training data and trained weights are intentionally not
included in this GitHub version.
