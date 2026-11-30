# Implementation blueprint

This document reconciles the original PDF plan with the executable pipeline. See the generated reports for measured results; the original PDF describes intentions, not completed experiments.

## Task and label contract

Input: one normalized 187-sample heartbeat. Output: five probabilities in fixed order N, S, V, F, Q. N is a grouped annotation category, not an assertion that a patient is healthy. Q includes unclassifiable/ paced-related annotations and is not an out-of-distribution detector.

## Original CNN comparison model

Input tensor: `(batch, 1, 187)`. Three convolution blocks use 32, 64, and 128 filters respectively, each with kernel 5, padding 2, BatchNorm, ReLU, and max pooling by 2. Adaptive global average pooling feeds dropout 0.3, a 128→64 linear layer, ReLU, dropout 0.3, and a 64→5 linear layer. Training uses raw logits with weighted cross entropy; inference applies softmax.

Seed 42; Adam learning rate 0.001; batch size 256; at most 20 epochs; early stopping patience 6 based on five-class validation macro F1. Class weights are calculated only from the training fold. The saved checkpoint includes its class mapping, dataset hash, input contract, best epoch, and validation score. CPU, CUDA, and Apple MPS selection is supported; exact numerical reproducibility across platforms is not guaranteed.

## Active ResNet with SE attention

The active model is `se_resnet1d` version 1, loaded from `models/deep/se_resnet1d_calibrated_seed42/se_resnet1d.pt`. It accepts `(batch, 1, 187)` waveforms and returns five logits. A 32-channel kernel-7 stem feeds three two-convolution kernel-5 residual stages with 32/64/128 channels and strides 1/2/2. SE channel gates weight the learned branch before shortcut addition. Four adaptive temporal bins preserve coarse position; a 64-unit dense head, ReLU, dropout 0.1 and a five-logit output complete the **214,433-parameter** model. Portable bin means match adaptive pooling values and gradients on CPU and MPS.

Both fixed candidate widths reused the exact original indices and dataset hash. Training used square-root inverse-frequency class weights, AdamW at 0.001 with weight decay 0.0001, cosine decay toward 0.00001, clipping at 5, batch 256, seed 42, up to 50 epochs and patience 15. The earlier CNN, compact ResNet and tuned ResNet checkpoints remain loadable and preserved. This is a combined configuration comparison, not isolated proof of attention's benefit or a novel algorithm.

Selection uses validation macro F1 and predefined non-regression guards for accuracy, macro precision, macro recall and S/F class F1. The selected epoch **50** achieves **98.90% validation accuracy / 0.9413 macro F1**. Frozen comparative test performance is **98.79% accuracy / 0.9312 macro F1**. The full before/after four-metric comparison is `reports/deep_learning/overall_metrics_round2/comparison.json`; selection and protocol are stored beside it. Individual class precision/recall may trade off even when all aggregate measures and class F1 improve.

The app displays the actual architecture, waveform, category scores and batch exports. Validation and matching frozen benchmark panels show macro precision/recall, accuracy/F1, per-class results and confusion matrices. Exact checkpoint SHA-256, architecture, epoch, class order and dataset identity are checked before showing benchmark evidence. Missing/incompatible checkpoints disable inference. The shared inference path applies the recorded scalar score temperature; class rankings are preserved.

The existing CSV benchmark has already been inspected. Patient independence and real-photo accuracy remain unverified. Channel attention weights are not presented as clinical findings. Formal report/PPT drafts remain pending the user's final project decisions.

## Two separate evaluation protocols

1. **Existing pre-segmented CSVs.** Use the supplied test partition. Split the supplied training partition 80/20 with stratification. This is a beat-level experiment; patient independence is unverified because subject IDs are absent.
2. **Original WFDB records.** Use MLII; fourth-order Butterworth 0.5–40 Hz filtering with forward/backward application; windows −0.25/+0.45 seconds around reference annotation locations; polyphase resampling to 187 samples; per-beat min-max normalization. Exclude four paced records and merge subject groups 201/202. Use the first fold of shuffled five-fold StratifiedGroupKFold for the held-out test partition, then again within training for validation, seed 42. Verify pairwise subject separation. This is a custom split, not a claim to reproduce a published DS1/DS2 benchmark.

The two preprocessing protocols differ and produce separate models and reports. Reference annotation segmentation and next-beat timing make the raw experiment offline. An independent R-peak detector remains future work.

## Historical features and comparisons

Tree models use waveform mean, standard deviation, extrema, range, median, energy, slopes, peak position, above-half fraction, zero fraction, skewness, kurtosis, relative spectral-band energies, and local-section means/standard deviations. These are not clinically validated interval measurements. The raw experiment adds previous/next R–R intervals and their ratio; isolated CSVs cannot supply these features.

Random Forest: 200 trees, minimum leaf size 2, balanced class weights. XGBoost: histogram trees, up to 400 rounds, depth 5, learning rate 0.05, 0.9 row/column subsampling, training-derived inverse-frequency sample weights, and validation log-loss early stopping with patience 30. Baselines use exactly the CNN's saved training/validation indices and test data, verified by dataset hash.

Soft voting averages the three base probability vectors. Weighted voting normalizes the three base validation macro F1 scores into weights. Class order is checked before combination. Selection uses validation macro F1; test results never determine ensemble weights. Stacking is not needed for the implemented voting comparison and remains an alternative extension.

## Reporting and limits

Report accuracy, five-class macro F1, class precision/recall/F1/support, and a confusion matrix. Include an always-majority baseline, learning curves, seed, versions, split counts, patient groups where available, and a dataset SHA-256. Class F is rare; after paced-record exclusion Q is especially sparse. Always inspect class supports. Absent classes receive zero F1 under the explicit five-label macro convention.

A single split is not external validation or an uncertainty estimate. Neither model probabilities nor the educational demo have been clinically validated. The app uses the selected ResNet with SE attention trained on CSV heartbeats. Its evaluation display separates validation metrics, the matching frozen benchmark and the original models' test comparison. CSV inputs must satisfy the prepared-input contract; image inputs follow the separate experimental process below. Current report and presentation files are in [submission/Milestone_4](submission/Milestone_4/START_HERE.txt), with current comparisons, diagrams and source-image results. Superseded root-level reports and slides were removed.

## Experimental image import

`ecg_image.py` uses Pillow and SciPy rather than an additional image model. Upload automatically corrects supported rotations and small tilts, selects the longest clear trace, detects dark or blue ink, extracts the centerline, and shows the selection and an extraction overlay. This selects a region geometrically, without recognizing its lead identity. Upright-peak geometry resolves upside-down orientation for supported waveforms; negative-QRS or unusual morphologies remain a limitation. Obvious ambiguity, clipping, inadequate resolution, or missing peak candidates stop conversion. These checks do not prove an extraction is correct.

For paper strips, the converter verifies large red/pink grid boxes from heavier lines every five small intervals. Ambiguous or inconsistent grids require an explicit box-width override or a clearer image. Paper speed cannot be inferred from grid geometry alone: untagged inputs explicitly assume 25 mm/s, with an optional 50-mm/s override and the assumption recorded in exports. The signal is resampled at 125 Hz, normalized, and segmented from detected positive R peaks using 1.2 times the median R–R interval, then padded to 187 samples. Only complete windows are accepted. This approximates the [published heartbeat preprocessing](https://arxiv.org/html/1805.00794); real-photo performance is unmeasured. Bundled plots identify their prepared 187-sample contract through PNG format metadata containing no class label. Untagged prepared plots require an explicit format override; they are not inferred from filenames or classifier outputs.

Preparation and per-heartbeat predictions run on upload and are reused within the local session until the file, settings, or active checkpoint changes. Optional manual corrections and extraction previews remain available in expanders; no review checkbox is required to trigger inference. Image results and their prediction exports are marked experimental. Extracted waveforms go to the same active ResNet as CSV inputs; there is no separate trained image classifier. The [reconstruction report](reports/image_import/ROUNDTRIP.md) and [teacher demo answer key](<testing samples/teacher demo/README.md>) record the active checkpoint's outputs on existing fixtures, without measuring clinical image accuracy. Automatic-processing checks cover rotations, tilt, trace selection, timing recovery, and failure handling on controlled fixtures. Real-photo evaluation, perspective correction, lead identification, and comprehensive digitization evaluation remain further work.

## Data sources

Four published ECG printout images from the [PhysioNet eye-tracking ECG dataset](https://physionet.org/content/eye-tracking-ecg/1.0.0/) are retained as source-pixel crops in teacher examples 07–10. The difficult fifth candidate was omitted at the user's request. `08_prepare_external_images.py` applies fixed native-coordinate crops, 99th-percentile channel white balance and contrast 1.7, then evaluates the same automatic paper-image path used by the app. All four original footers specify 25 mm/s. Original bytes, licence, hashes and crop coordinates are preserved. Four crops yield 34 windows and 10 review flags; actual model outputs are recorded in [EXTERNAL_IMAGES.md](<testing samples/teacher demo/EXTERNAL_IMAGES.md>) and `reports/image_import/external_images.json`. Their source conditions are not beat-level reference labels: no external image accuracy/F1 is computed. Tiny raster-gap repair and a 65%-height prominent-peak heuristic improve extraction, but do not validate morphology or lead selection.

- [MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/)
- [Official signal, subject, and annotation notes](https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm)
- [Group-stratified splitting documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

Original data citation: Moody G, Mark R. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305.

## Score calibration and review policy

The same selected weights use scalar temperature 2.8541 fitted on a stratified half of the existing validation rows and audited on the remaining half. Those rows were already used in model selection; the audit is not a pristine holdout. Temperature does not alter class rankings. A separate existing benchmark audit records lower NLL/Brier/ECE with identical predictions. Scores below 80% or a top-two gap below 20 percentage points trigger an uncertainty warning; these are research rules rather than clinical thresholds. Exports preserve the candidate class and explicit review flags. See `07_calibrate_scores.py`, `ecg_confidence.py`, and `reports/deep_learning/se_resnet1d_calibrated_seed42/reliability_report.json`.
