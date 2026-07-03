# Source Signal Library Example

This folder contains a tiny preview of the short-time source waveform library used before sep-loc dataset construction.

Files:

- `source_signals_literature_mixed_0p4s/literature_mixed_bowel_source_0000.csv`
- `source_signals_literature_mixed_0p4s/literature_mixed_bowel_source_0001.csv`
- `source_signals_literature_mixed_0p4s/literature_mixed_bowel_source_0002.csv`

Each source CSV contains:

- `time_s`: timestamp.
- `literature_mixed_bowel_source`: normalized dry bowel sound waveform.

Preview metadata:

- `metadata_preview.csv`: summary for a few generated source waveforms.
- `episodes_preview.csv`: generated bowel-sound episodes inside each waveform.
- `components_preview.csv`: individual IWC components used to synthesize episodes.

The complete short-time source library is intentionally not included. The full workflow can regenerate it with:

```bash
python -u scripts/generate_literature_mixed_bowel_sources.py \
  --output-dir data/source_signals_literature_mixed_0p4s_500 \
  --num-signals 500 \
  --duration-s 0.4 \
  --min-episodes 1 \
  --max-episodes 3 \
  --seed 2026
```
