# Short Mixed Three-Source Result

Best model:

```text
Conv-TasNet + DPRNN
```

Key settings:

```text
Conv-TasNet encoder/decoder
DPRNN separator
sigmoid latent masks
source-conditioned localization head
detached localization backbone
--coord-weight 0.4
```

Test metrics:

| Metric | Value |
|---|---:|
| Mean coordinate error | 12.299 mm |
| Median coordinate error | 7.990 mm |
| P90 coordinate error | 23.510 mm |
| SI-SDR | 11.778 dB |
| Dry-source SI-SDR | 13.060 dB |
| Separation MSE | 0.00885 |
| Dry-source MSE | 0.00187 |

This result indicates that the DPRNN separator improves short-time multi-source bowel sound separation, which also benefits coordinate regression.
