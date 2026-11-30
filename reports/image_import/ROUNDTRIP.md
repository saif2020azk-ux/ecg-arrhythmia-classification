# Image digitization smoke check

Five clean PNG renderings of existing held-out demo CSVs were converted back to signals. This checks a controlled round trip only; it is not an image-classification benchmark or validation on real photos.

Active model: **1D ResNet with SE attention** (`models/deep/se_resnet1d_calibrated_seed42/se_resnet1d.pt`).
Architecture: `se_resnet1d`. Checkpoint SHA-256: `588f8372516088ece6ee98f6a3e316097a6d4d3932625fc9b4354519f3c02e20`.

| Image | Normalized signal RMSE | Active model on CSV | Active model on extracted trace |
|---|---:|---|---|
| heartbeat_01.png | 0.00607 | N | N |
| heartbeat_02.png | 0.00544 | S | S |
| heartbeat_03.png | 0.00385 | V | V |
| heartbeat_04.png | 0.00456 | F | F |
| heartbeat_05.png | 0.00493 | Q | Q |

Matching CSV and extracted-trace predictions can both be wrong. Compare the recorded dataset labels in `testing samples/README.md`; input-path agreement is not classification accuracy.

The artificial paper-strip fixture produced 4 complete windows with a recovered median R–R interval of 0.800 seconds (designed interval: 0.800 seconds).

These PNGs are renderings, not patient photographs. No numerical result here should be presented as diagnostic accuracy or evidence of generalization to photographed ECGs.
