# Dataset Builder Config Examples

This folder contains small, representative inputs used by the sep-loc dataset
construction pipeline.

## Source Position Library

```text
source_library_base254_support_10k.csv
```

This CSV is the source-position catalog used by the dataset builder. Each row
represents one candidate bowel-sound source point in millimetres:

```text
xs_mm, ys_mm, zs_mm
```

During dataset construction, the builder randomly selects source points from
this catalog, then calls the MLP acoustic surrogate to predict the corresponding
source-to-9-sensor transfer response.

## Long-Time Source Waveform Example

```text
source_signal_example_long_8s/
  literature_mixed_bowel_source_long_0000.csv
  metadata.csv
  episodes.csv
  components.csv
  summary.json
```

This is a single 8.1 s dry-source waveform example generated from mixed
IWC-constrained bowel-sound episodes. It demonstrates the format of the
long-time waveform library used by the final dataset builder.

The waveform CSV contains:

| Column | Meaning |
|---|---|
| `time_s` | Time stamp in seconds |
| `literature_mixed_bowel_source` | Normalized dry bowel-sound waveform |

The metadata files describe the generated bowel-sound episodes and individual
IWC components. Full waveform libraries are intentionally not committed; they
can be regenerated with `scripts/generate_literature_mixed_bowel_sources.py`.
