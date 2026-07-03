# MLP Training Data Example

`9sensors/9sensors_1.csv` is a representative COMSOL-exported training file for the acoustic surrogate.

Each row corresponds to one receiver sensor and one frequency for a fixed source position.

Important columns:

- `point_index`: receiver point index; `1..9` are the body-surface sensors used by sep-loc.
- `x_mm`, `y_mm`, `z_mm`: receiver/sensor coordinate.
- `freq_hz`: frequency bin.
- `real`, `imag`: complex pressure / transfer response components.
- `abs`, `arg`: amplitude and phase derived from the complex response.
- `xs_mm`, `ys_mm`, `zs_mm`: source coordinate.

The MLP surrogate learns:

```text
(source coordinate, sensor coordinate, frequency) -> complex transfer response
```

Full MLP training data are not included because the original COMSOL export set is large.
