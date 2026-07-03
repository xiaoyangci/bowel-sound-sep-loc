# Examples

`tiny_short_dataset` contains a minimal 3-sample dataset copied from local smoke tests:

- `train/sample_000000.npz`
- `val/sample_000001.npz`
- `test/sample_000002.npz`
- `metadata.json`

It is included so readers can inspect the expected `.npz` schema. It is too small for meaningful training.

Each sample contains arrays such as:

- `mixture`: 9-channel mixed sensor signal
- `sources`: per-source 9-channel sensor contribution
- `dry_sources`: source waveforms before propagation
- `coords_mm`: source coordinates in millimeters
- `delays`: planned source delays
- `gains`: source gains
