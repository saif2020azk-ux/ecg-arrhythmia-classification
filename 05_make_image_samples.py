"""Render demonstration images; these are not real patient photographs."""
from pathlib import Path
import argparse
import hashlib
import json
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ecg_image import convert_ecg_image, extract_trace, paper_strip_to_beats, prepared_plot_to_beat, read_ecg_image
from ecg_pipeline import APP_MODEL_PATH, CLASS_CODES, MODEL_DISPLAY_NAMES, ROOT, load_checkpoint, predict_cnn


def active_model():
    """Use the same checkpoint as the app, with explicit provenance."""
    import torch
    torch.set_num_threads(2)
    digest = hashlib.sha256(APP_MODEL_PATH.read_bytes()).hexdigest()
    model, checkpoint = load_checkpoint(APP_MODEL_PATH)
    if hashlib.sha256(APP_MODEL_PATH.read_bytes()).hexdigest() != digest:
        raise ValueError("The active checkpoint changed while loading; refresh only a frozen model.")
    identity = {
        "model_architecture": checkpoint.get("architecture", "cnn"),
        "model_checkpoint": str(APP_MODEL_PATH.relative_to(ROOT)),
        "checkpoint_sha256": digest,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "dataset_sha256": checkpoint.get("dataset_sha256"),
    }
    return model, identity


def model_title(identity):
    return MODEL_DISPLAY_NAMES.get(
        identity["model_architecture"], identity["model_architecture"])


def evaluation_summary(identity):
    """Describe matching saved evidence without assigning old scores to a new model."""
    model_path = ROOT / identity["model_checkpoint"]
    summary = {"validation": None, "benchmark": None}
    try:
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != identity["checkpoint_sha256"]:
            return summary
        run = json.loads((model_path.parent / "manifest.json").read_text())
        if (run["architecture"] != identity["model_architecture"]
                or run["dataset_sha256"] != identity["dataset_sha256"]
                or run["best_epoch"] != identity["checkpoint_epoch"]):
            return summary
        validation_path = model_path.parent / f"{identity['model_architecture']}_validation_metrics.json"
        validation = json.loads(validation_path.read_text())
        summary["validation"] = {
            "accuracy": validation["accuracy"], "macro_f1": validation["macro_f1"],
            "source": str(validation_path.relative_to(ROOT)),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return summary
    benchmark = ROOT / "reports/deep_learning" / model_path.parent.name / "benchmark"
    try:
        recorded = json.loads((benchmark / "manifest.json").read_text())
        if (recorded["status"] != "complete"
                or recorded["architecture"] != identity["model_architecture"]
                or recorded["checkpoint_sha256"] != identity["checkpoint_sha256"]
                or recorded["dataset_sha256"] != identity["dataset_sha256"]
                or recorded["checkpoint_epoch"] != identity["checkpoint_epoch"]):
            return summary
        test_path = benchmark / f"{identity['model_architecture']}_test_metrics.json"
        test = json.loads(test_path.read_text())
        if (not np.isclose(test["accuracy"], recorded["test_accuracy"])
                or not np.isclose(test["macro_f1"], recorded["test_macro_f1"])):
            return summary
        summary["benchmark"] = {
            "accuracy": test["accuracy"], "macro_f1": test["macro_f1"],
            "source": str(test_path.relative_to(ROOT)),
        }
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return summary


def retain_previous_predictions(manifest, identity):
    """Retain each prior checkpoint's observations once when refreshing fixtures."""
    old_hash = manifest.get("checkpoint_sha256")
    if not old_hash or old_hash == identity["checkpoint_sha256"]:
        return
    history = manifest.setdefault("prediction_history", [])
    if any(previous.get("checkpoint_sha256") == old_hash for previous in history):
        return
    snapshot = {key: manifest[key] for key in (
        "model_architecture", "model_checkpoint", "checkpoint_sha256",
        "checkpoint_epoch", "dataset_sha256") if key in manifest}
    observation_fields = ("image", "csv", "test_row_zero_based", "dataset_label",
                          "model_on_original_csv", "model_on_uploaded_image",
                          "original_model_scores", "image_model_scores",
                          "image_sha256", "csv_sha256")
    # Deep-copy JSON values before refresh mutates the current observations.
    snapshot["examples"] = json.loads(json.dumps([
        {key: row[key] for key in observation_fields if key in row}
        for row in manifest["examples"]
    ]))
    history.append(snapshot)


def performance_text(identity):
    summary = evaluation_summary(identity)
    validation = summary["validation"]
    if validation is None:
        return ("Open the app's **Active model evaluation (validation)** panel for matching results. "
                "Saved validation results were unavailable or did not match this checkpoint; no prior-model score is substituted.")
    text = (f"Matching saved validation accuracy is {validation['accuracy']:.2%} and macro F1 is "
            f"{validation['macro_f1']:.4f}; source: `{validation['source']}`. "
            "Validation selected the checkpoint, so these are not independent test scores. ")
    benchmark = summary["benchmark"]
    if benchmark is None:
        text += "A matching completed separate test evaluation was not found."
    else:
        text += (f"The separately frozen existing CSV benchmark achieved {benchmark['accuracy']:.2%} "
                 f"accuracy and {benchmark['macro_f1']:.4f} macro F1; source: `{benchmark['source']}`. "
                 "This benchmark has already been inspected in earlier experiments.")
    return text


def draw_plot(x, y, path, size, limits, major, minor, metadata=None):
    fig = plt.figure(figsize=size, dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=limits, ylim=(-0.1, 1.1))
    for spacing, color in [(minor, "#ffdddd"), (major, "#eebbbb")]:
        for location in np.arange(limits[0], limits[1] + spacing / 2, spacing):
            ax.axvline(location, color=color, linewidth=0.7)
    for location in np.arange(-0.1, 1.11, 0.1):
        ax.axhline(location, color="#ffdddd", linewidth=0.7)
    ax.plot(x, y, color="black", linewidth=1.4)
    ax.set_axis_off()
    fig.savefig(path, dpi=100, metadata=metadata)
    plt.close(fig)


def main():
    directory = ROOT / "testing samples/images"
    directory.mkdir(parents=True, exist_ok=True)
    originals, converted, errors = [], [], []
    for number in range(1, 6):
        beat = np.loadtxt(ROOT / f"testing samples/heartbeat_{number:02d}.csv", delimiter=",").astype(np.float32)
        target = directory / f"heartbeat_{number:02d}.png"
        draw_plot(np.arange(187), beat, target, (12, 3.2), (0, 186), 25, 5,
                  {"ECGInputFormat": "prepared-heartbeat-187-v1"})
        restored = prepared_plot_to_beat(extract_trace(read_ecg_image(target.read_bytes())))[0]
        originals.append(beat)
        converted.append(restored)
        errors.append(float(np.sqrt(np.mean((beat - restored) ** 2))))
    t = np.arange(2001) / 500
    signal = np.full_like(t, 0.18)
    for peak in np.arange(0.4, 4, 0.8):
        signal += 0.75 * np.exp(-0.5 * ((t - peak) / 0.014) ** 2)
        signal += 0.16 * np.exp(-0.5 * ((t - peak - 0.22) / 0.055) ** 2)
    paper_path = directory / "paper_strip_demo.png"
    draw_plot(t, signal, paper_path, (20, 3.2), (0, 4), 0.2, 0.04,
              {"ECGPaperSpeed": "25"})
    paper = paper_strip_to_beats(extract_trace(read_ecg_image(paper_path.read_bytes())), 100, 25)
    (directory / "README.md").write_text(
        "# Image import demonstrations\n\n"
        "These images are generated illustrations, not photographs of patient ECG printouts.\n\n"
        "## Try the paper-strip workflow\n\n"
        "1. Choose **ECG image** in the input selector.\n"
        "2. Upload `paper_strip_demo.png`. This is an artificial repeating waveform for testing extraction, with no clinical ground-truth category.\n"
        "3. Alignment, trace selection, grid detection, conversion, and prediction run automatically. The image carries its 25-mm/s demonstration speed as metadata.\n"
        "4. Inspect the selected trace, cyan extraction overlay, and per-heartbeat results.\n"
        "5. Optional corrections are in **Advanced image settings**. These are experimental model outputs.\n\n"
        "## Try an image of a prepared heartbeat\n\n"
        "Upload `heartbeat_01.png` through `heartbeat_05.png` directly. A format tag identifies them as prepared 187-sample plots, including padding; it contains no class label. These render the matching held-out CSV samples. The grid is decorative in these plots. If metadata was removed by an editor, select **Prepared heartbeat plot (demo)** in **Advanced image settings**.\n\n"
        "Real photos require separate evaluation. Passing these demonstrations does not validate clinical or arbitrary-image use.\n"
    )
    model, identity = active_model()
    before = predict_cnn(model, np.stack(originals), "cpu").argmax(1)
    after = predict_cnn(model, np.stack(converted), "cpu").argmax(1)
    report = ROOT / "reports/image_import"
    report.mkdir(parents=True, exist_ok=True)
    lines = ["# Image digitization smoke check", "",
             "Five clean PNG renderings of existing held-out demo CSVs were converted back to signals. This checks a controlled round trip only; it is not an image-classification benchmark or validation on real photos.", "",
             f"Active model: **{model_title(identity)}** (`{identity['model_checkpoint']}`).",
             f"Architecture: `{identity['model_architecture']}`. Checkpoint SHA-256: `{identity['checkpoint_sha256']}`.", "",
             "| Image | Normalized signal RMSE | Active model on CSV | Active model on extracted trace |",
             "|---|---:|---|---|"]
    for number, (error, source, restored) in enumerate(zip(errors, before, after), start=1):
        lines.append(f"| heartbeat_{number:02d}.png | {error:.5f} | {CLASS_CODES[source]} | {CLASS_CODES[restored]} |")
    lines.extend(["", "Matching CSV and extracted-trace predictions can both be wrong. Compare the recorded dataset labels in `testing samples/README.md`; input-path agreement is not classification accuracy.", "",
                  f"The artificial paper-strip fixture produced {len(paper.beats)} complete windows with a recovered median R–R interval of {paper.rr_seconds:.3f} seconds (designed interval: 0.800 seconds).", "",
                  "These PNGs are renderings, not patient photographs. No numerical result here should be presented as diagnostic accuracy or evidence of generalization to photographed ECGs.", ""])
    (report / "ROUNDTRIP.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Images saved in {directory}")


def make_teacher_demo():
    """Build outcome-selected illustrations, explicitly not a new benchmark."""
    model, identity = active_model()
    with np.load(ROOT / "processed/mitbih.npz", allow_pickle=False) as data:
        x, y = data["X_test"], data["y_test"]
    destination = ROOT / "testing samples/teacher demo"
    destination.mkdir(parents=True, exist_ok=True)
    rows = []

    def render(beat, path):
        draw_plot(np.arange(187), beat, path, (12, 3.2), (0, 186), 25, 5,
                  {"ECGInputFormat": "prepared-heartbeat-187-v1"})
        converted = convert_ecg_image(read_ecg_image(path.read_bytes()))
        return predict_cnn(model, converted.beats, "cpu")[0]

    def save_example(number, index, image_bytes, source_scores, image_scores, purpose, examined):
        image_name = f"example_{number:02d}.png"
        csv_name = f"example_{number:02d}.csv"
        (destination / image_name).write_bytes(image_bytes)
        np.savetxt(destination / csv_name, x[index][None, :], delimiter=",", fmt="%.9g")
        rows.append({"image": image_name, "csv": csv_name, "test_row_zero_based": int(index),
                     "dataset_label": CLASS_CODES[int(y[index])],
                     "model_on_original_csv": CLASS_CODES[int(source_scores.argmax())],
                     "model_on_uploaded_image": CLASS_CODES[int(image_scores.argmax())],
                     "original_model_scores": dict(zip(CLASS_CODES, map(float, source_scores))),
                     "image_model_scores": dict(zip(CLASS_CODES, map(float, image_scores))),
                     "purpose": purpose, "candidates_examined": examined,
                     "image_sha256": hashlib.sha256(image_bytes).hexdigest()})

    with tempfile.TemporaryDirectory(prefix="ecg-teacher-demo-") as temporary:
        rendered = Path(temporary) / "candidate.png"
        for category, code in enumerate(CLASS_CODES):
            indices = np.flatnonzero(y == category)[:256]
            original_scores = predict_cnn(model, x[indices], "cpu")
            for order, (index, source_scores) in enumerate(zip(indices, original_scores), start=1):
                if int(source_scores.argmax()) != category:
                    continue
                try:
                    image_scores = render(x[index], rendered)
                except ValueError:
                    continue
                if int(image_scores.argmax()) == category:
                    save_example(category + 1, index, rendered.read_bytes(), source_scores, image_scores,
                                 "Selected correctly classified illustration; not an accuracy sample", order)
                    break
            else:
                raise RuntimeError(f"No suitable {code} illustration among the first 256 class examples.")

        previous_example = np.loadtxt(ROOT / "testing samples/heartbeat_03.csv", delimiter=",").astype(np.float32)
        matches = np.flatnonzero(np.all(np.isclose(x, previous_example, atol=1e-7, rtol=1e-6), axis=1))
        if len(matches) != 1:
            raise RuntimeError("The original failure example could not be uniquely matched to the test dataset.")
        index = int(matches[0])
        source_scores = predict_cnn(model, x[index:index + 1], "cpu")[0]
        image_scores = render(x[index], rendered)
        save_example(6, index, rendered.read_bytes(), source_scores, image_scores,
                     "Previously discussed heartbeat_03 example, which the original CNN misclassified; current predictions are recorded separately", None)

    manifest = {"selection": "For each class, scan its first 256 test rows in dataset order and take the first correctly classified on both the original signal and automatic image path. Also retain the previously discussed heartbeat_03 example, regardless of its current prediction.",
                "intended_use": "Illustrative teacher demo only. Selection used predictions; this is not a random sample or accuracy estimate.",
                "source": "processed/mitbih.npz: X_test and y_test; dataset labels supply the reference answers",
                **identity, "selection_model": identity.copy(),
                "examples": rows}
    write_teacher_demo(destination, manifest)


def refresh_teacher_demo():
    """Re-evaluate the existing fixtures without changing their images or CSVs."""
    destination = ROOT / "testing samples/teacher demo"
    manifest = json.loads((destination / "manifest.json").read_text())
    model, identity = active_model()
    retain_previous_predictions(manifest, identity)
    # Preserve the original selection provenance and original CNN observations.
    if "selection_model" not in manifest:
        manifest["selection_model"] = {
            "model_architecture": "cnn", "model_checkpoint": "models/csv/cnn.pt",
            "checkpoint_sha256": manifest["checkpoint_sha256"],
        }
    if "full_csv_test_accuracy" in manifest:
        manifest["historical_original_cnn"] = {
            **manifest["selection_model"],
            "full_csv_test_accuracy": manifest.pop("full_csv_test_accuracy"),
            "full_csv_test_macro_f1": manifest.pop("full_csv_test_macro_f1"),
        }
    with np.load(ROOT / "processed/mitbih.npz", allow_pickle=False) as data:
        x, y = data["X_test"], data["y_test"]
    for row in manifest["examples"]:
        image_bytes = (destination / row["image"]).read_bytes()
        if hashlib.sha256(image_bytes).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image has changed since selection: {row['image']}")
        csv_bytes = (destination / row["csv"]).read_bytes()
        csv_hash = hashlib.sha256(csv_bytes).hexdigest()
        if row.get("csv_sha256", csv_hash) != csv_hash:
            raise ValueError(f"CSV has changed since selection: {row['csv']}")
        beat = np.loadtxt(destination / row["csv"], delimiter=",").astype(np.float32).reshape(1, -1)
        index = row["test_row_zero_based"]
        if not np.allclose(beat[0], x[index], atol=1e-7, rtol=1e-6):
            raise ValueError(f"CSV no longer matches its recorded dataset row: {row['csv']}")
        if row["dataset_label"] != CLASS_CODES[int(y[index])]:
            raise ValueError(f"Reference label no longer matches the dataset: {row['csv']}")
        if "cnn_on_original_csv" in row:
            row["historical_original_cnn"] = {
                "on_original_csv": row.pop("cnn_on_original_csv"),
                "on_uploaded_image": row.pop("cnn_on_uploaded_image"),
                "image_model_scores": row.pop("image_model_scores"),
                "purpose_at_selection": row["purpose"],
            }
        original_scores = predict_cnn(model, beat, "cpu")[0]
        conversion = convert_ecg_image(read_ecg_image(image_bytes))
        image_scores = predict_cnn(model, conversion.beats, "cpu")[0]
        row.update({
            "model_on_original_csv": CLASS_CODES[int(original_scores.argmax())],
            "model_on_uploaded_image": CLASS_CODES[int(image_scores.argmax())],
            "original_model_scores": dict(zip(CLASS_CODES, map(float, original_scores))),
            "image_model_scores": dict(zip(CLASS_CODES, map(float, image_scores))),
            "csv_sha256": csv_hash,
        })
        if row["image"] == "example_06.png":
            row["purpose"] = "Previously discussed heartbeat_03 example, which the original CNN misclassified; current predictions are recorded separately"
        elif manifest["selection_model"]["model_architecture"] == "cnn":
            row["purpose"] = "Originally selected as a successful original-CNN illustration; retained unchanged for the current model"
    manifest.update(identity)
    if manifest["selection_model"]["model_architecture"] == "cnn":
        manifest["selection"] = "Originally selected with the original 1D CNN: for each class, scan its first 256 test rows in dataset order and take the first correctly classified on both the original signal and automatic image path. Also retain the previously discussed heartbeat_03 CNN failure. Current-model refreshes do not reselect these files."
    manifest["refresh_policy"] = "Existing six images, CSVs, labels and test-row provenance retained; predictions recomputed with the app's active checkpoint. No replacements selected."
    write_teacher_demo(destination, manifest)


def write_teacher_demo(destination, manifest):
    """Keep the human answer key and machine-readable predictions consistent."""
    identity = {key: manifest[key] for key in ("model_architecture", "model_checkpoint", "checkpoint_sha256",
                                             "checkpoint_epoch", "dataset_sha256") if key in manifest}
    selection = manifest["selection_model"]
    rows = manifest["examples"]
    for row in rows:
        row.setdefault("csv_sha256", hashlib.sha256((destination / row["csv"]).read_bytes()).hexdigest())
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    original_selection = selection["model_architecture"] == "cnn" and identity["model_architecture"] != "cnn"
    selection_text = (
        "The first five were originally selected because the original 1D CNN classified their CSV and image correctly; the sixth preserves a previously discussed CNN error. All six images and CSVs have been retained unchanged and re-evaluated with the active model. They were not reselected for ResNet."
        if original_selection else
        f"The first five were selected because {model_title(selection)} classified their CSV and image correctly. The sixth retains the previously discussed heartbeat_03 example regardless of its current prediction."
    )
    lines = ["# Teacher demonstration set", "",
             "**Examples 01–06** are plots of labeled test-set beats, not patient photographs. " + selection_text + " This is an illustrative, outcome-selected demo, not a random sample or evidence of accuracy. Labels are used only to check predictions afterward.", "",
             "**Examples 07–10** are prepared crops of published ECG image files. See [external image sources and actual results](EXTERNAL_IMAGES.md). Use the automatic paper-image route for these files; the prepared-plot instructions below apply only to 01–06.", "",
             f"Active model: **{model_title(identity)}** (`{identity['model_checkpoint']}`).",
             f"Architecture: `{identity['model_architecture']}`. Checkpoint SHA-256: `{identity['checkpoint_sha256']}`.", "",
             "## Upload instructions: examples 01–06", "",
             "Choose **ECG image** in the input selector, then upload each PNG directly using default automatic preparation. The PNG format tag contains only the prepared-input contract, not a category label. If metadata is removed, choose **Prepared heartbeat plot (demo)** under **Advanced image settings**. CSV counterparts contain 187 values without labels.", "",
             "## Current answer key: examples 01–06", "", "| Image | True dataset label | Active model on CSV | Active model on image | Role |", "|---|---|---|---|---|"]
    for row in rows:
        role = "Previously discussed CNN error" if row["image"] == "example_06.png" else "Originally CNN-selected" if original_selection else "Selected successful illustration"
        lines.append(f'| {row["image"]} | {row["dataset_label"]} | {row["model_on_original_csv"]} | {row["model_on_uploaded_image"]} | {role} |')
    lines.extend(["", "## A short presentation sequence", "",
                  "1. Explain the 187-value input and five-category output.",
                  "2. Upload a few examples to demonstrate the workflow, explaining their original selection and checking against the current answer key.",
                  "3. Upload example 06 and discuss its true V label, the original CNN's Q prediction, and the active model's recorded prediction.",
                  "4. " + performance_text(identity) + " Historical original-CNN test results are in `reports/csv/REPORT.md`; they do not describe the active ResNet.",
                  "5. Explain that this CSV evaluation does not measure patient-photo accuracy, patient independence is unverified, and the app remains an educational prototype.",
                  "", "Suggested wording: ‘These selected examples demonstrate the interface. The answer key shows the active model's predictions on the same files. Performance measurements come from the reported evaluation split, and image performance needs separate validation.’", "",
                  "`manifest.json` records source rows, selection-model provenance, active scores, file hashes and checkpoint hashes. Original CNN observations are preserved separately when available. `prediction_history` retains previous active-checkpoint observations when a refresh changes the checkpoint.", "",
                  "## Commands (from the project folder)", "",
                  "Refresh predictions and this answer key while keeping all six images and CSVs unchanged:", "", "```bash", ".venv/bin/python 05_make_image_samples.py --refresh-teacher-demo", "```", "",
                  "To deliberately rebuild and overwrite the demonstration files, select new successful illustrations using the app's active checkpoint, plus the previously discussed heartbeat_03 example:", "", "```bash", ".venv/bin/python 05_make_image_samples.py --teacher-demo", "```", "",
                  "Rebuilding is outcome-based selection; results from the rebuilt examples are not an accuracy estimate.", ""])
    (destination / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--teacher-demo", action="store_true", help="Overwrite teacher fixtures with active-model-selected illustrations and the previous heartbeat_03 example.")
    modes.add_argument("--refresh-teacher-demo", action="store_true", help="Re-evaluate existing teacher fixtures with the active model, preserving their image and CSV files.")
    options = parser.parse_args()
    if options.teacher_demo:
        make_teacher_demo()
    elif options.refresh_teacher_demo:
        refresh_teacher_demo()
    else:
        main()
