# Teacher demonstration set

**Examples 01–06** are plots of labeled test-set beats, not patient photographs. The first five were originally selected because the original 1D CNN classified their CSV and image correctly; the sixth preserves a previously discussed CNN error. All six images and CSVs have been retained unchanged and re-evaluated with the active model. They were not reselected for ResNet. This is an illustrative, outcome-selected demo, not a random sample or evidence of accuracy. Labels are used only to check predictions afterward.

**Examples 07–10** are prepared crops of published ECG image files. See [external image sources and actual results](EXTERNAL_IMAGES.md). Use the automatic paper-image route for these files; the prepared-plot instructions below apply only to 01–06.

Active model: **1D ResNet with SE attention** (`models/deep/se_resnet1d_calibrated_seed42/se_resnet1d.pt`).
Architecture: `se_resnet1d`. Checkpoint SHA-256: `588f8372516088ece6ee98f6a3e316097a6d4d3932625fc9b4354519f3c02e20`.

## Upload instructions: examples 01–06

Choose **ECG image** in the input selector, then upload each PNG directly using default automatic preparation. The PNG format tag contains only the prepared-input contract, not a category label. If metadata is removed, choose **Prepared heartbeat plot (demo)** under **Advanced image settings**. CSV counterparts contain 187 values without labels.

## Current answer key: examples 01–06

| Image | True dataset label | Active model on CSV | Active model on image | Role |
|---|---|---|---|---|
| example_01.png | N | N | N | Originally CNN-selected |
| example_02.png | S | S | S | Originally CNN-selected |
| example_03.png | V | V | V | Originally CNN-selected |
| example_04.png | F | F | F | Originally CNN-selected |
| example_05.png | Q | Q | Q | Originally CNN-selected |
| example_06.png | V | V | V | Previously discussed CNN error |

## A short presentation sequence

1. Explain the 187-value input and five-category output.
2. Upload a few examples to demonstrate the workflow, explaining their original selection and checking against the current answer key.
3. Upload example 06 and discuss its true V label, the original CNN's Q prediction, and the active model's recorded prediction.
4. Matching saved validation accuracy is 98.90% and macro F1 is 0.9413; source: `models/deep/se_resnet1d_calibrated_seed42/se_resnet1d_validation_metrics.json`. Validation selected the checkpoint, so these are not independent test scores. The separately frozen existing CSV benchmark achieved 98.79% accuracy and 0.9312 macro F1; source: `reports/deep_learning/se_resnet1d_calibrated_seed42/benchmark/se_resnet1d_test_metrics.json`. This benchmark has already been inspected in earlier experiments. Historical original-CNN test results are in `reports/csv/REPORT.md`; they do not describe the active ResNet.
5. Explain that this CSV evaluation does not measure patient-photo accuracy, patient independence is unverified, and the app remains an educational prototype.

Suggested wording: ‘These selected examples demonstrate the interface. The answer key shows the active model's predictions on the same files. Performance measurements come from the reported evaluation split, and image performance needs separate validation.’

`manifest.json` records source rows, selection-model provenance, active scores, file hashes and checkpoint hashes. Original CNN observations are preserved separately when available. `prediction_history` retains previous active-checkpoint observations when a refresh changes the checkpoint.

## Commands (from the project folder)

Refresh predictions and this answer key while keeping all six images and CSVs unchanged:

```bash
.venv/bin/python 05_make_image_samples.py --refresh-teacher-demo
```

To deliberately rebuild and overwrite the demonstration files, select new successful illustrations using the app's active checkpoint, plus the previously discussed heartbeat_03 example:

```bash
.venv/bin/python 05_make_image_samples.py --teacher-demo
```

Rebuilding is outcome-based selection; results from the rebuilt examples are not an accuracy estimate.
