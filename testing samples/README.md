# Testing samples

Upload any heartbeat CSV here to the app, then click **Classify heartbeat**.
Each CSV contains one real heartbeat from the held-out MIT-BIH test data: 187 normalized values, without a header or category label.

## Reference answers

These are the dataset labels for checking the prediction afterward. They are not passed to the model. Predictions can differ from these labels.

| File | Dataset category |
|---|---|
| heartbeat_01.csv | N — Normal category |
| heartbeat_02.csv | S — Supraventricular ectopic |
| heartbeat_03.csv | V — Ventricular ectopic |
| heartbeat_04.csv | F — Fusion |
| heartbeat_05.csv | Q — Unclassifiable / paced |

The app uses the trained compact 1D ResNet configured by `APP_MODEL_PATH` in `ecg_pipeline.py`; its active caption and evaluation panels identify the current model and matching results.
These five examples are for demonstration. The active model's directory contains its validation metrics and training manifest. A separate completed benchmark, when available, is stored under `reports/deep_learning/<run-name>/benchmark/` and displayed separately from validation. The `teacher demo/README.md` answer key records the checkpoint identity and matching evidence after refresh. `reports/csv/REPORT.md` contains historical original-CNN test results.

The `images` folder contains PNG plots of these same signals. The `teacher demo` folder contains six existing plots and paired CSVs with a current ResNet answer key; they were originally selected using the original CNN and have been retained unchanged.

From the project folder, regenerate the standard images and their round-trip report using the app's active model:

```bash
.venv/bin/python 05_make_image_samples.py
```

Refresh only the existing teacher-demo predictions and answer key, preserving all six images and CSVs:

```bash
.venv/bin/python 05_make_image_samples.py --refresh-teacher-demo
```

`--teacher-demo` deliberately overwrites the teacher-demo files with newly selected successful examples for the active checkpoint, plus the previously discussed `heartbeat_03` example. Such selected examples cannot establish accuracy.
