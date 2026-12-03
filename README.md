# Automated Heartbeat Classification from ECG Signals

An educational ECG research project that classifies **prepared, single-heartbeat waveforms** into five AAMI-style categories: N, S, V, F, and Q. The Streamlit app serves a trained PyTorch **1D ResNet with SE channel attention**. The project also preserves an earlier 1D CNN experiment and its Random Forest, XGBoost, and voting comparisons.

The active **1D ResNet with SE attention**, selected at **epoch 50**, achieves **98.90% validation accuracy and 0.9413 validation macro F1**. Its frozen existing test benchmark is **98.79% accuracy and 0.9312 macro F1**. The new configuration was selected using validation accuracy, macro precision, macro recall and macro F1, with no S/F class F1 regression. Patient independence and patient-photo accuracy remain unverified.

This is not a medical device and has not been clinically validated. A single-beat prediction does not diagnose a patient or an entire recording.

## Run the application

The existing environment is sufficient; no installation is needed on this machine.

For a fresh clone, create a virtual environment and install the application dependencies first:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The active trained checkpoint and small teacher-demo CSV/image files are included. CSV and image uploads can run without the full dataset. The built-in **Demo samples** selector and full-data training/evaluation require the separately prepared `processed/mitbih.npz` archive. For a demonstration without that archive, upload files from `testing samples/teacher demo/`.

**In your editor:** open `app.py` and click **Run Python File ▶**. The file automatically uses the project's `.venv`, starts Streamlit, and opens the app in your browser. Keep the terminal running while using the app; press **Ctrl+C** there to stop it. After code updates, restart the server once to load all module changes. You can launch it from a terminal:

```bash
.venv/bin/python -m streamlit run app.py
```

The app loads the already-trained **1D ResNet with SE attention** from `models/deep/se_resnet1d_calibrated_seed42/se_resnet1d.pt` and identifies the active model in the interface. Both CSV input and extracted image waveforms use this checkpoint. The main workflow is **CSV signal → Classify heartbeat → Predicted category**. The user supplies the waveform; they do not choose or need to know its category. The model predicts N, S, V, F, or Q. Use **Demo samples** for an optional demonstration, or download an unlabeled sample CSV from **CSV format and a sample file** and upload it yourself.

Upload headerless rows containing 187 normalized samples (optionally followed by a label), or a `time,amplitude` CSV with exactly 187 uniformly spaced samples of one prepared beat. Inputs must be finite and in [0, 1]; flat signals and unsupported lengths are rejected. The app does not silently resample arbitrary recordings or convert their physical units. Uploaded labels are removed from model input, not used to generate predictions. Each row in a multi-heartbeat upload receives its own prediction. If the ResNet checkpoint is missing or invalid, classification is disabled; the app does not substitute the original CNN.

The output includes all five model probabilities, a predicted category, educational context, and downloadable batch predictions with model identity. The custom Pulse Studio interface uses HTML/CSS, a dark green sidebar, responsive benchmark cards, and a JavaScript canvas viewer with sample inspection and a grid toggle. Input controls sit beside the waveform and category scores, with batch exports below. Separate evidence panels distinguish active validation, the matching frozen benchmark, and historical model comparisons. Scores use temperature calibration fitted on prepared CSV validation beats; patient-photo scores have not been calibrated. Q is a learned category, not a signal-quality detector.

## ECG image input (experimental)

**ECG image is the default input.** Upload a PNG/JPEG photograph of a paper strip;
there is no separate conversion or classification step. The app automatically
extracts complete heartbeats, prepares 187 normalized samples per beat for the
existing SE-ResNet, and shows predictions. The extraction review opens alongside
the workflow so you can inspect the selected trace. Prepared CSV and demo inputs
remain available in the source selector.

For a paper-strip photograph:

1. Upload the image. Alignment, trace selection, grid detection, heartbeat extraction, and prediction run automatically. For supported screenshots with red/pink ECG grids, the app first locates a measurable paper region and excludes surrounding page content before resizing and extraction. Quarter-turn rotations and small tilts are supported for clear traces on a light background.
2. Inspect **View selected trace and extraction**. The selected trace is outlined in green, the extracted waveform is cyan, and orange markers indicate R-peak candidates. All complete extracted heartbeats receive individual predictions; use the row selector to inspect them.
3. For untagged paper images, **25 mm/s is explicitly assumed**. If the printout says 50 mm/s, change **Paper speed** in **Advanced image settings**. Grid pixels alone cannot identify paper speed. Exports record the assumption.
4. If automatic extraction fails, use the optional format, box-width, ink, crop, and rotation controls in **Advanced image settings**. No conversion button or review checkbox is required. Download the extracted beat CSVs or prediction results as needed.

The converter uses existing **Pillow** for image handling, **NumPy/SciPy** for trace extraction and signal processing, and the existing **PyTorch** classifier. No extra image-processing framework or trained image model is required. Altair, already included with Streamlit, draws the extraction review chart. No packages were installed for this feature.

The paper-strip path verifies a red/pink or grey grid with heavier lines every five small intervals, samples at 125 Hz, forms windows of 1.2 times the median detected R–R interval, and pads complete windows to 187 values. Missing or ambiguous grid spacing stops prediction unless a large-box width is supplied explicitly. This follows the broad preprocessing approach in the [heartbeat dataset paper](https://arxiv.org/html/1805.00794), but cropping, normalization, peak detection, and photographed signals can differ from the training distribution. **Prepared heartbeat plot (demo)** is a separate input contract for already-prepared 187-sample windows, including padding; it must not be used to bypass paper calibration.

Upload `testing samples/images/paper_strip_demo.png` directly. It is an artificial test waveform, not a patient photograph, and carries its 25-mm/s demonstration speed as metadata. The other five PNGs render the existing demo CSVs and carry a format tag identifying a prepared 187-sample plot. These tags contain no class labels; filenames and dataset labels never determine predictions. If an editor removes the format tag, choose **Prepared heartbeat plot (demo)** in **Advanced image settings**. See [image sample instructions](<testing samples/images/README.md>). Regenerate these fixtures with `python 05_make_image_samples.py`.

**Limits:** this is a small digitization prototype, not a general ECG-report reader. It tries longer traces first and falls back to shorter candidates when extraction, grid calibration, or heartbeat segmentation fails, without identifying the lead. Contrast thresholds are retried automatically; grey-grid calibration uses a robust column projection. Browser-screenshot handling is checked with generated fixtures; this does not establish performance on arbitrary webpages. Selection does not use printed diagnoses, webpage titles, predicted categories, or scores. Orientation uses upright-peak geometry and can fail for unusual or negative-QRS morphologies. Perspective distortion, overlapping traces, dark grids, faint ink, blur, and shadows can prevent conversion. Basic checks reject obvious extraction failures; they cannot establish that an accepted extraction is correct. Inputs and prepared results remain in the local app session; the converter does not send images to an external service. Automatic preparation improves the upload workflow, not the classifier's measured accuracy.

The **CSV accuracy figures do not apply to images**. The [five-image reconstruction check](reports/image_import/ROUNDTRIP.md) records how rendering and extraction affect predictions from the active checkpoint. Use the refreshed [teacher demo answer key](<testing samples/teacher demo/README.md>) for the existing demo files; predictions from the original CNN need not match ResNet. These selected examples do not measure accuracy. The feature is unvalidated on real patient photos and must not guide clinical decisions. The [PhysioNet ECG image challenge](https://moody-challenge.physionet.org/2024/) treats digitization and classification as distinct evaluation tasks.

### Published ECG image examples

`testing samples/teacher demo/example_07.png` through `example_10.png` are single-lead crops of four published ECG printout images from the [PhysioNet eye-tracking dataset](https://physionet.org/content/eye-tracking-ecg/1.0.0/). They retain source waveform pixels and use documented crops, white balance and contrast preparation. They are separate from the generated plots 01–06. The difficult fifth candidate was omitted at the user's request.

Upload these four through **ECG image** with automatic paper preparation. They produce **34 extracted heartbeat windows**, with **10 review flags**, using the active checkpoint. Actual predicted counts, source descriptions, licences and preparation are in [EXTERNAL_IMAGES.md](<testing samples/teacher demo/EXTERNAL_IMAGES.md>). Source conditions are not beat-level N/S/V/F/Q annotations; these examples do not supply image accuracy or F1. The ventricular-paced source produces two N predictions, demonstrating that even unflagged image predictions can disagree with the source condition.

The converter repairs at most two-pixel horizontal raster gaps and accepts prominent upright peaks above 65% of the strip's normalized maximum, rather than requiring almost identical peak heights. This remains a heuristic; accepted extraction does not establish correct segmentation. Rebuild the four crops and record all outputs offline with:

```bash
.venv/bin/python -B 08_prepare_external_images.py
```

## Current submission files

The [Milestone 4 folder](submission/Milestone_4/START_HERE.txt) contains the current **four-page IEEE conference-style report**, an editable DOCX, a **10-slide PPTX**, a PDF slide backup, and speaking notes. Both report and presentation include model comparison tables, processing/architecture diagrams, the confusion matrix and actual external-image outputs. Earlier root-level report/presentation files have been replaced by this single current set.

## Score reliability and uncertain predictions

The deployed weights are the selected SE-ResNet with scalar temperature calibration (T=2.8541). Calibration preserves the predicted class for every benchmark beat; it improves the probability estimates rather than raising their displayed values. Low scores can become lower after correcting overconfidence.

`07_calibrate_scores.py` fits temperature on 8,755 stratified validation rows and audits on the other 8,756. Both halves belong to validation data already used for checkpoint selection, so they are not pristine holdouts. The method is [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html). On the separate, already-inspected CSV benchmark, NLL decreased from 0.09979 to 0.04790, Brier score from 0.02159 to 0.01991, and 15-bin expected calibration error from 0.00947 to 0.00156. Accuracy and macro F1 remain 98.79% and 0.9312. See `reports/deep_learning/se_resnet1d_calibrated_seed42/reliability_report.json`.

Predictions below an 80% top score, or with a top-two margin below 20 percentage points, receive an **Uncertain — review required** warning and show the closest alternatives. These are research review rules, not medical thresholds. CSV exports retain the original leading class and include `review_required`, `prediction_status`, and `score_temperature`; the review policy does not relabel errors or improve reported accuracy by discarding difficult beats. Real-photo calibration and performance remain unverified.

## Current attention model and overall evaluation

The active architecture is `se_resnet1d`: a 32-channel kernel-7 stem, three residual stages with 32/64/128 channels and kernel-5 convolutions, squeeze-and-excitation channel gates before residual addition, four temporal average bins, and a 64-unit classification head with dropout 0.1. It contains **214,433 parameters**. Pooling preserves coarse waveform position; the attention gates reweight learned channels. This uses established [SE attention](https://arxiv.org/abs/1709.01507), not a new residual-learning algorithm or a pretrained model.

Two fixed widths (16 and 32) were trained on the original saved training/validation rows. Both used AdamW, square-root inverse-frequency class weighting, cosine learning-rate decay, clipping, seed 42 and a 50-epoch budget with patience 15. Architecture, head size and training budget changed together, so this is a combined configuration comparison rather than an isolated attention ablation.

The [selection protocol](reports/deep_learning/overall_metrics_round2/protocol.json) requires all four aggregate validation measures to meet the previous model, a strict macro-F1 gain, and no S/F class F1 regression. Eligible checkpoints are ranked by validation macro F1, then accuracy and size. The [frozen selection](reports/deep_learning/overall_metrics_round2/selection.json) and [complete comparison](reports/deep_learning/overall_metrics_round2/comparison.json) record this decision before the selected model's benchmark inference.

| Metric | Previous validation | Current validation | Previous test | Current test |
|---|---:|---:|---:|---:|
| Accuracy | 98.40% | 98.90% | 98.23% | 98.79% |
| Macro precision | 92.17% | 94.96% | 91.73% | 94.35% |
| Macro recall | 91.52% | 93.36% | 90.83% | 92.00% |
| Macro F1 | 0.9184 | 0.9413 | 0.9125 | 0.9312 |

The app now exposes all four aggregate metrics, per-class precision/recall/F1/support and actual confusion matrices. Confusion heatmaps use true categories as rows and predicted categories as columns; colours show row proportions while cells/tooltips retain counts. Metrics are displayed only when their saved checkpoint identity matches the active weights. Improvements in aggregate scores do not imply that every individual class precision and recall rises.

To repeat the selected configuration, choose a new empty output:

```bash
.venv/bin/python -B 02_train_cnn.py \
  --architecture se_resnet1d --base-channels 32 --pool-bins 4 \
  --split-from models/csv --output models/deep/se_resnet1d_run2 \
  --epochs 50 --patience 15 --threads 1 --batch-size 256 \
  --class-weight-power 0.5 --optimizer adamw --weight-decay 0.0001 \
  --scheduler cosine --minimum-learning-rate 0.00001 \
  --dropout 0.1 --gradient-clip 5 --device auto --validation-only
```

After validation selection, evaluate the frozen new run separately:

```bash
.venv/bin/python -B 06_evaluate_deep.py \
  --run models/deep/se_resnet1d_run2 \
  --output reports/deep_learning/se_resnet1d_run2/benchmark --threads 1
```

This supplied CSV test benchmark has already been inspected in earlier experiments. It is not a pristine final holdout; unseen-patient and real-photo performance remain unverified. Formal report/PPT drafts have not been regenerated for this configuration.

## Reproduce the earlier compact ResNet

The following section documents the preserved pre-attention model and its completed results.



The residual model accepts `(batch, 1, 187)` and produces five logits. Its **44,629 parameters** comprise a 16-channel kernel-7 stem, three two-convolution residual blocks with 16/32/64 channels and kernel 5, strides 1/2/2, identity/projected shortcuts, global average pooling, and a five-class linear head. The earlier checkpoint uses dropout **0.1**; the original experiment used 0.3.

The completed tuned run is `models/deep/resnet1d_tuned_mps_seed42/`. It retains the exact original CNN training and validation indices, verified against the dataset hash. The earlier model uses square-root inverse-frequency class weights, AdamW with weight decay 0.0001, cosine learning-rate decay from 0.001 toward 0.00001, gradient clipping at 5, batch size 256, seed 42, a 40-epoch budget, and patience 12. These settings were changed together; this is a configuration comparison, not an isolated ablation. Original trainer defaults remain available for reproducibility.

Use a new, empty directory to repeat the tuned configuration:

```bash
.venv/bin/python -B 02_train_cnn.py \
  --architecture resnet1d --split-from models/csv \
  --output models/deep/resnet1d_tuned_run2 \
  --epochs 40 --patience 12 --batch-size 256 --threads 1 \
  --class-weight-power 0.5 --optimizer adamw --weight-decay 0.0001 \
  --scheduler cosine --minimum-learning-rate 0.00001 \
  --dropout 0.1 --gradient-clip 5 --device auto --validation-only
```

Checkpoint selection uses **validation macro F1**. ResNet training defaults to validation-only inference; no test predictions are needed to select the checkpoint. Each run saves its architecture-aware checkpoint, manifest, exact split, history, validation probabilities, metrics, confusion matrix and learning curves. Existing nonempty runs are protected.

The earlier run selected **epoch 33**: **98.40% validation accuracy / 0.9184 macro F1**. The initial ResNet's 94.83% / 0.8249 and the earlier CNN's 96.20% / 0.8317 are on the same validation rows. The interrupted four-epoch CPU attempt is preserved as interrupted, not counted as a completed run. Its replacement MPS experiment completed separately.

After model selection, `06_evaluate_deep.py` evaluates a frozen checkpoint without training or tuning. It verifies checkpoint and dataset identity, saved split integrity and complete-run status, and writes a separate output directory while preserving the original training artifacts. For a new training run:

```bash
.venv/bin/python -B 06_evaluate_deep.py \
  --run models/deep/resnet1d_tuned_run2 \
  --output reports/deep_learning/resnet1d_tuned_run2/benchmark --threads 1
```

The earlier checkpoint's separately recorded benchmark is **98.23% test accuracy / 0.9125 test macro F1** on 21,892 supplied test beats. These data have been inspected in prior experiments and demonstrations, so this is an existing comparative benchmark, not a pristine final holdout. CSVs omit patient IDs. Neither these scores nor selected demonstrations measure unseen-patient or patient-photo accuracy.

Evidence: [selection protocol](reports/deep_learning/resnet1d_tuned_mps_seed42/selection_protocol.json), [validation metrics](reports/deep_learning/resnet1d_tuned_mps_seed42/resnet1d_validation_metrics.json), [frozen benchmark](reports/deep_learning/resnet1d_tuned_mps_seed42/benchmark/manifest.json), and [before/after comparison](reports/deep_learning/resnet1d_tuned_mps_seed42/comparison.json).

## Reproduce the original CSV experiment

Run from the project directory. The existing archive has 87,554 training beats and 21,892 test beats, each containing 187 samples.

```bash
# Needed only if processed/mitbih.npz is missing. Displays exploratory plots.
python 01_explore_data.py

# Saves the best validation-macro-F1 checkpoint, test metrics, and plots.
python 02_train_cnn.py

# Trains baselines and compares both voting ensembles using exactly the CNN split.
python 03_train_baselines.py
```

Training uses a stratified 80/20 split of the supplied training partition for training/validation, seed 42, class-weighted cross entropy, Adam, at most 20 epochs, and early stopping. Test data is not used for checkpoint selection or ensemble weights. Random Forest uses class weights; XGBoost uses training-derived sample weights and validation-loss early stopping. No test-set tuning is implemented.

Generated reports: [original CSV results](reports/csv/REPORT.md). These historical reports contain accuracy, five-class macro F1, per-class precision/recall/F1/support, confusion matrices, learning curves, dataset hashes, and experiment settings. A majority-class baseline shows why accuracy alone is insufficient. The original CNN's **95.91% test accuracy** and ensemble results belong to those models; they are not active ResNet scores.

**Important protocol distinction:** the supplied CSVs have no patient identifiers. These results cannot establish performance on unseen patients. R–R intervals cannot be recovered from isolated CSV beats, so the CSV baselines use morphology/statistical features only.

Existing experiment outputs are preserved: reruns must use a new directory.

```bash
python 02_train_cnn.py --output models/csv_run2 --epochs 20
python 03_train_baselines.py --run models/csv_run2
```

`--device auto` chooses CUDA, then MPS, then CPU. CPU is supported. Models are local generated artifacts and are ignored by Git; reports are small shareable artifacts. Do not unpickle externally supplied Random Forest artifacts.

On macOS, the baseline script uses PyTorch's existing bundled OpenMP library for its own process so XGBoost can load without a separate installation. It does not change your shell configuration or installed packages. To regenerate reports from the saved local baseline artifacts without retraining, use `python 03_train_baselines.py --report-only`.

## Patient-separated raw-recording experiment

A separate preprocessing script reads original WFDB recordings, selects MLII by lead name, filters 0.5–40 Hz, extracts annotation-centered windows from −0.25 to +0.45 seconds, resamples each to 187 samples, and applies per-beat min-max normalization. This intentionally differs from the supplied CSV preprocessing; the two protocols must not be mixed.

```bash
# Downloads public MIT-BIH source files into the ignored dataset directory.
# Omit --download if all required .hea/.dat/.atr files are already present.
python 04_prepare_raw.py --download
python 02_train_cnn.py --data processed/mitbih_patient.npz --output models/patient
python 03_train_baselines.py --data processed/mitbih_patient.npz --run models/patient
```

This experiment uses 44 records, excluding paced records 102, 104, 107, and 217. Records 201 and 202 belong to the same subject and are explicitly grouped together. A fixed first fold of `StratifiedGroupKFold` selects test groups; the same procedure within the training partition selects validation groups. No subject group appears in more than one partition. The pipeline checks this before training.

Raw-recording tree features also include previous and next R–R intervals. Reference beat annotations supply beat locations, the filter is forward/backward, and next R–R uses a future beat: this is **offline, annotation-assisted heartbeat classification**, not a validated real-time R-peak detector. Non-beat annotation symbols are excluded and recorded. Rare Q support may be very small or absent in validation/test; inspect supports and do not claim paced-beat detection from this experiment. Macro F1 consistently averages all five labels, assigning zero F1 to absent classes.

Patient experiment reports, when generated: `reports/patient/REPORT.md`. The Streamlit app uses the ResNet trained on prepared CSV heartbeats and retains that CSV preprocessing contract.

Current execution status: the original CSV CNN, both baselines, both ensembles, and reports have completed. The selected ResNet with SE attention has completed training and a separately recorded frozen benchmark, and is integrated into the redesigned app. Earlier models are preserved. Original-recording preprocessing is tested with generated local WFDB fixtures. The real raw-recording experiment has **not** run: the initial download stalled and a retry was not approved. No patient-separated performance is claimed.

## Files

| File | Purpose |
|---|---|
| `01_explore_data.py` | CSV exploration, class plots, compressed arrays |
| `ecg_pipeline.py` | Model architecture, shared data validation, splitting, feature extraction, metrics, CSV parsing |
| `ecg_models.py` | CNN, compact residual and SE residual architectures |
| `02_train_cnn.py` | CNN/ResNet training, saved-split reuse, checkpoint selection, evaluation, provenance |
| `06_evaluate_deep.py` | Frozen checkpoint evaluation with preserved training artifacts |
| `07_calibrate_scores.py` | Validation-fitted score calibration and reliability evidence |
| `08_prepare_external_images.py` | Reproducible published-image crops, provenance and app-path evaluation |
| `ecg_ui.py` | Class results, confusion heatmaps and matching model-evidence panels |
| `ecg_frontend.py` | Custom HTML/CSS interface and JavaScript ECG viewer |
| `.streamlit/config.toml` | Green native UI theme |
| `03_train_baselines.py` | Random Forest, XGBoost, two ensembles, comparison reports |
| `04_prepare_raw.py` | WFDB download/preprocessing and patient-grouped dataset |
| `ecg_image.py` | Experimental image trace extraction, time calibration, and beat segmentation |
| `05_make_image_samples.py` | Generate image demonstration fixtures and reconstruction report |
| `app.py` | Streamlit inference, visualization, batch export |
| `tests/` | Standard-library unit tests and Streamlit integration tests |
| `requirements.txt` | Direct dependency versions recorded from the existing environment |
| `PROJECT_BLUEPRINT.md` | Current implementation methodology and scope |
| `Project_Diary.docx` | Project history and progress |
| `submission/Milestone_4/` | Current IEEE-style report, presentation, editable files, sources and speaking notes |

## Verification

```bash
python -B -m unittest discover -s tests -v
```

Core tests use synthetic arrays; application tests use a local trained checkpoint and skip if it is absent. Tests cover CSV layouts, preservation of the first row, malformed inputs, class mapping, probability validation, macro F1, patient leakage, checkpoint reload consistency, and real Streamlit inference. No extra testing package is required.

## Dependencies and data

Python with NumPy, pandas, SciPy, Matplotlib, PyTorch, scikit-learn, XGBoost, wfdb, Streamlit, joblib, Pillow, and Altair. `requirements.txt` records the environment used for these runs; full experiment versions are also stored in manifests. On a different machine, create your own virtual environment and install those requirements. Full datasets and historical model weights are excluded from Git. The active calibrated SE ResNet checkpoint, its small run artifacts, demonstration inputs, and saved evaluation evidence are included.

Place `mitbih_train.csv` and `mitbih_test.csv` in `ECG_Signals_Dataset/` for the original experiment. The existing `ptbdb_normal.csv` and `ptbdb_abnormal.csv` are not used: their binary task does not directly validate this five-class classifier.

Sources: [MIT-BIH database and citation](https://physionet.org/content/mitdb/1.0.0/), [official record/annotation documentation](https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm), [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html). Cite the original data when presenting results.

## Further research

Remaining extensions include repeated patient-grouped evaluation with uncertainty estimates, external validation with a compatible label mapping, probability calibration, independently evaluated R-peak detection, explainability, and model compression. Stacking is an alternative research extension; the implemented ensembles use soft and validation-weighted voting. These are separate from the working training/evaluation/demo pipeline.
