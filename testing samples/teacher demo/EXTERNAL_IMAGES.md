# External ECG images: examples 07–10

These four images come from published ECG image files in the [PhysioNet eye-tracking ECG dataset](https://physionet.org/content/eye-tracking-ecg/1.0.0/). They are not plots generated from this project’s training/test arrays. They are existing ECG printout images, not a new phone-photograph validation cohort.

The user requested that the difficult fifth candidate be omitted. Four usable crops are retained; selection used source description and extraction feasibility, never agreement with a target class.

## Upload

Choose **ECG image** and upload `example_07.png` through `example_10.png` with default settings. Keep the automatic paper-image route. Do not select **Prepared heartbeat plot (demo)** for these files.

Each image contains one selected lead segment. The app can extract several beats and can assign different predictions to different beats. Use the heartbeat selector to inspect all extracted windows.

## Actual results with the active model

| File | Published recording condition | Selected lead | Extracted beats | Predicted counts | Review flags |
|---|---|---|---:|---|---:|
| example_07.png | Normal sinus rhythm | II | 10 | N: 9, F: 1 | 2 |
| example_08.png | Left bundle branch block | V5 | 8 | N: 4, V: 4 | 4 |
| example_09.png | Atrial flutter | II | 14 | N: 7, V: 4, F: 3 | 4 |
| example_10.png | Ventricular paced rhythm | aVL | 2 | N: 2 | 0 |

**These are extraction/prediction results, not an accuracy test.** The sources describe recording conditions but do not provide beat-by-beat N/S/V/F/Q annotations. No external-image accuracy, precision, recall or F1 is calculated. Source conditions are never passed to the classifier. Atrial flutter is not the same class as isolated supraventricular ectopic beats; left bundle branch block can belong to the dataset’s N grouping. A heartbeat category cannot establish the full ECG diagnosis. Even high image-derived scores can be wrong.

## Preparation and provenance

Original downloaded files are preserved in `external originals/`. Crops remove adjacent leads, labels, calibration pulses and page footers. Crop coordinates and selected leads were fixed by visual inspection before inference. All four use the same 99th-percentile per-channel white balance and fixed contrast factor 1.7; there is no waveform redrawing, AI generation, time-axis warping or prediction-driven crop adjustment. Each original visibly prints 25 mm/s; the PNG stores only that physical speed, without a class or prepared-beat tag. The converter detects the grid scale.

`external_sources.json` records URLs, original hashes, licence, dimensions and native crop coordinates. `reports/image_import/external_images.json` records the checkpoint hash, all predictions, scores, review flags, detected scale and conversion details. Extracted CSVs and trace overlays are in `reports/image_import/external_images/`.

## Attribution and licence

Source authors: Mohammed Tahri Sqalli, Dena Al-Thani, Mohamed Elshazly and Mohammed Al-Hijji. Eye Tracking Dataset for the 12-Lead Electrocardiogram Interpretation of Medical Practitioners and Students, version 1.0.0, PhysioNet, 2022. DOI: [10.13026/gsr5-8b11](https://doi.org/10.13026/gsr5-8b11). The dataset is distributed under the [Open Data Commons Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The original licence is retained in `external originals/PHYSIONET_LICENSE.txt`; these derived sample files retain the source attribution and applicable terms.

- **example_07.png:** [Normal_Sinus_Rhythm.jpg](https://physionet.org/files/eye-tracking-ecg/1.0.0/ECGs/ECG_Images/Normal_Sinus_Rhythm.jpg); changes: selected-lead crop, white balance, contrast, PNG encoding.
- **example_08.png:** [Left_Bundle_Branch_Block.jpg](https://physionet.org/files/eye-tracking-ecg/1.0.0/ECGs/ECG_Images/Left_Bundle_Branch_Block.jpg); changes: selected-lead crop, white balance, contrast, PNG encoding.
- **example_09.png:** [Atrial_Flutter.jpg](https://physionet.org/files/eye-tracking-ecg/1.0.0/ECGs/ECG_Images/Atrial_Flutter.jpg); changes: selected-lead crop, white balance, contrast, PNG encoding.
- **example_10.png:** [Ventricular_Paced_Rhythm.jpg](https://physionet.org/files/eye-tracking-ecg/1.0.0/ECGs/ECG_Images/Ventricular_Paced_Rhythm.jpg); changes: selected-lead crop, white balance, contrast, PNG encoding.

Rebuild and evaluate offline:

```bash
.venv/bin/python -B 08_prepare_external_images.py
```

If original files are missing, download the exact pinned source versions first:

```bash
.venv/bin/python -B 08_prepare_external_images.py --download
```
