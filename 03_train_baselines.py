"""Compare feature-based baselines and validation-weighted ensembles on the CNN split."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ecg_pipeline import (CLASS_CODES, ROOT, extract_features, file_hash, load_dataset,
                          metrics, report_evaluation, save_json)


def describe_parameters(model):
    # XGBoost's legitimate missing-value sentinel is NaN; JSON uses a description.
    return {key: ("NaN (missing-value sentinel)" if isinstance(value, float) and np.isnan(value) else value)
            for key, value in model.get_params().items()}


def prepare_macos_openmp():
    """Use the existing PyTorch runtime for this process; change no installation."""
    if sys.platform != "darwin" or os.environ.get("ECG_BASELINE_OPENMP_READY"):
        return
    import torch
    library = Path(torch.__file__).parent / "lib/libomp.dylib"
    if library.exists():
        environment = os.environ.copy()
        existing = environment.get("DYLD_LIBRARY_PATH", "")
        environment["DYLD_LIBRARY_PATH"] = str(library.parent) + (":" + existing if existing else "")
        environment["ECG_BASELINE_OPENMP_READY"] = "1"
        os.execve(sys.executable, [sys.executable, "-B", *sys.argv], environment)


def main():
    prepare_macos_openmp()
    from xgboost import XGBClassifier
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "processed/mitbih.npz")
    parser.add_argument("--run", type=Path, default=ROOT / "models/csv")
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--report-only", action="store_true", help="Reuse this run's locally saved baseline models and probabilities without retraining.")
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    if file_hash(args.data) != manifest["dataset_sha256"]:
        parser.error("Dataset differs from the CNN experiment. Use exactly the same archive.")
    if not (args.run / "cnn_probabilities.npz").exists():
        parser.error("Finish CNN training before baseline comparison.")
    if (args.run / "comparison.json").exists() and not args.report_only:
        parser.error("This comparison already exists. Use a new experiment directory to retrain.")
    data = load_dataset(args.data)
    with np.load(args.run / "split.npz", allow_pickle=False) as split:
        train, val = split["train"], split["validation"]
    with np.load(args.run / "cnn_probabilities.npz", allow_pickle=False) as stored:
        if "test" not in stored:
            parser.error("This CNN run deferred test evaluation. Evaluate its frozen checkpoint before comparing test predictions.")
        validation = {"cnn": stored["validation"]}
        testing = {"cnn": stored["test"]}
    x, feature_names = extract_features(data["X_train"], data.get("rr_train"))
    xt, _ = extract_features(data["X_test"], data.get("rr_test"))
    y, yt = data["y_train"], data["y_test"]
    counts = np.bincount(y[train], minlength=5)
    class_weights = len(train) / (5 * counts)
    seed = manifest["seed"]
    estimators = {
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                 class_weight="balanced", random_state=seed, n_jobs=2),
        "xgboost": XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                                 objective="multi:softprob", num_class=5, eval_metric="mlogloss",
                                 early_stopping_rounds=30, random_state=seed, n_jobs=2),
    }
    elapsed = {}
    for name, model in estimators.items():
        started = time.monotonic()
        if args.report_only:
            if name == "xgboost":
                model.load_model(args.run / "xgboost.json")
            else:
                model = joblib.load(args.run / "random_forest.joblib")
                estimators[name] = model
            with np.load(args.run / f"{name}_probabilities.npz", allow_pickle=False) as stored:
                validation[name], testing[name] = stored["validation"], stored["test"]
            elapsed[name] = None  # Training duration is unavailable when regenerating reports.
            continue
        print(f"Training {name} on {len(train):,} beats and {len(feature_names)} features...", flush=True)
        if name == "xgboost":
            model.fit(x[train], y[train], sample_weight=class_weights[y[train]],
                      eval_set=[(x[val], y[val])], verbose=False)
            model.save_model(args.run / "xgboost.json")
        else:
            model.fit(x[train], y[train])
            joblib.dump(model, args.run / "random_forest.joblib", compress=3)
        if not np.array_equal(model.classes_, np.arange(5)):
            raise ValueError("Baseline class order does not match CNN class order.")
        validation[name] = model.predict_proba(x[val])
        testing[name] = model.predict_proba(xt)
        np.savez_compressed(args.run / f"{name}_probabilities.npz",
                            validation=validation[name], test=testing[name])
        elapsed[name] = time.monotonic() - started
        print(f"{name} validation macro F1: {metrics(y[val], validation[name])['macro_f1']:.4f}", flush=True)
    base_names = list(validation)
    scores = np.array([metrics(y[val], validation[name])["macro_f1"] for name in base_names])
    weights = scores / scores.sum()
    for pool in [validation, testing]:
        stacked = np.stack([pool[name] for name in base_names])
        pool["soft_voting"] = stacked.mean(axis=0)
        pool["weighted_voting"] = np.average(stacked, axis=0, weights=weights)
    results = {}
    for name in validation:
        results[name] = {"validation": metrics(y[val], validation[name]),
                         "test": report_evaluation(args.run, name, yt, testing[name])}
    majority = np.zeros((len(yt), 5), dtype=np.float32)
    majority[:, counts.argmax()] = 1
    results["majority_baseline"] = {"test": metrics(yt, majority)}
    selected = max(validation, key=lambda name: results[name]["validation"]["macro_f1"])
    summary = {
        "protocol": manifest["protocol"], "dataset_sha256": manifest["dataset_sha256"],
        "results": results, "selected_by_validation": selected,
        "ensemble_weights": dict(zip(base_names, weights.tolist())),
        "feature_names": feature_names, "elapsed_seconds": elapsed,
        "openmp_runtime": "existing PyTorch runtime (process-local)" if os.environ.get("ECG_BASELINE_OPENMP_READY") else "system default",
        "baseline_config": {name: describe_parameters(estimator) for name, estimator in estimators.items()},
    }
    save_json(args.run / "comparison.json", summary)
    report = args.report_dir or ROOT / "reports" / args.run.name
    report.mkdir(parents=True, exist_ok=True)
    for filename in ["manifest.json", "comparison.json", "history.json", "learning_curves.png"]:
        shutil.copyfile(args.run / filename, report / filename)
    for name in validation:
        for suffix in ["metrics.json", "confusion_matrix.png"]:
            shutil.copyfile(args.run / f"{name}_{suffix}", report / f"{name}_{suffix}")
    lines = ["# ECG experiment results", "", f"Protocol: **{manifest['protocol']}**.", "",
             f"Seed: {seed}. Train: {len(train):,}; validation: {len(val):,}; test: {len(yt):,}.",
             f"Dataset SHA-256: `{manifest['dataset_sha256']}`.", "",
             "Checkpoints and ensemble weights were selected using validation data only. Test results are descriptive; do not use them to tune this experiment.", "",
             "| Model | Validation macro F1 | Test accuracy | Test macro F1 |",
             "|---|---:|---:|---:|"]
    for name, result in results.items():
        val_score = f"{result['validation']['macro_f1']:.4f}" if "validation" in result else "—"
        lines.append(f"| {name} | {val_score} | {result['test']['accuracy']:.4f} | {result['test']['macro_f1']:.4f} |")
    lines += ["", f"Validation-selected model: **{selected}**. The Streamlit app serves the CNN checkpoint.",
              "", "## Per-class test recall", "", "| Model | N | S | V | F | Q |", "|---|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        recalls = [f"{result['test']['per_class'][code]['recall']:.4f}" for code in CLASS_CODES]
        lines.append("| " + " | ".join([name] + recalls) + " |")
    lines += ["", "Full per-class precision, recall, F1, support, and confusion matrices are in the accompanying JSON and PNG files.",
              "", "## Limitations", "",
              "- Single prespecified split and seed; no confidence intervals or external validation.",
              "- Rare-class results can be unstable. Macro F1 always averages all five labels; a class absent from a partition receives zero F1. Check supports before interpreting it.",
              "- Softmax and tree probabilities are uncalibrated model scores.",
              "- Morphology features are statistical descriptors, not validated QRS-duration estimates.",
              "- No clinical validation; educational research only."]
    if "groups_train" not in data:
        lines.append("- CSV files omit patient IDs and neighboring-beat timing. Patient independence is unverified; R–R features are unavailable. These results do not demonstrate generalization to unseen patients.")
    else:
        lines.extend(["- Raw preprocessing uses reference beat annotations for segmentation, not an independently evaluated R-peak detector.",
                      "- Previous and next R–R intervals are included in tree features; next R–R requires a future beat, so this is offline evaluation.",
                      "- Paced records are excluded; the remaining Q class is sparse and is not representative of paced-beat detection."])
    lines += ["", "![Learning curves](learning_curves.png)", "", "![CNN confusion matrix](cnn_confusion_matrix.png)", ""]
    (report / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines[:22]), flush=True)
    print(f"Full report: {report / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
