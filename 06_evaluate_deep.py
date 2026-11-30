"""Evaluate a frozen deep-learning checkpoint without retraining or selecting it.

Model and hyperparameter selection must happen before this command. The supplied
CSV test partition is an already-inspected comparative benchmark, not a pristine
holdout or evidence of patient independence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from ecg_pipeline import (
    CLASS_CODES, ROOT, file_hash, load_checkpoint, load_dataset, predict_cnn,
    report_evaluation, save_json,
)


def verify_run(run: Path, data_path: Path):
    """Check checkpoint identity and reuse the trainer's saved-split safeguards."""
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Only a completed training run can receive a frozen evaluation.")
    architecture = manifest["architecture"]
    model_path = run / f"{architecture}.pt"
    checkpoint_hash = file_hash(model_path)
    model, checkpoint = load_checkpoint(model_path, "cpu")
    if file_hash(model_path) != checkpoint_hash:
        raise ValueError("The checkpoint changed while loading; freeze the run before evaluation.")
    digest = file_hash(data_path)
    if manifest.get("dataset_sha256") != digest or checkpoint.get("dataset_sha256") != digest:
        raise ValueError("Evaluation dataset hash does not match the trained checkpoint.")
    if (checkpoint.get("architecture", "cnn") != architecture
            or checkpoint["epoch"] != manifest["best_epoch"]):
        raise ValueError("Checkpoint and completed-run manifest disagree.")
    spec = importlib.util.spec_from_file_location("ecg_evaluation_training", ROOT / "02_train_cnn.py")
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    data = load_dataset(data_path)
    train, validation, protocol = training.experiment_split(data, manifest["seed"], run, digest)
    if len(train) != manifest["train_count"] or len(validation) != manifest["validation_count"]:
        raise ValueError("Saved split sizes disagree with the training manifest.")
    return model, checkpoint, manifest, data, validation, protocol, model_path, checkpoint_hash


def evaluate(run: Path, data_path: Path, output: Path, threads: int = 2):
    run, data_path, output = Path(run), Path(data_path), Path(output)
    if threads < 1:
        raise ValueError("Threads must be positive.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Evaluation output must be a new or empty directory.")
    if output.resolve() == run.resolve() or run.resolve() in output.resolve().parents:
        raise ValueError("Keep evaluation output separate from the preserved training run.")
    model, checkpoint, training, data, validation, protocol, model_path, checkpoint_hash = verify_run(run, data_path)
    torch.set_num_threads(threads)
    architecture = training["architecture"]
    # Capture the frozen checkpoint identity before making any predictions.
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "evaluating",
        "architecture": architecture,
        "class_codes": CLASS_CODES,
        "dataset_sha256": training["dataset_sha256"],
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint": str(model_path.resolve()),
        "checkpoint_epoch": checkpoint["epoch"],
        "train_count": training["train_count"],
        "validation_count": len(validation),
        "test_count": len(data["y_test"]),
        "protocol": protocol,
        "selection": "Checkpoint frozen before test inference; no selection or tuning in this command.",
        "limitations": [
            "Validation data selected the training checkpoint.",
            "The existing CSV test benchmark has been inspected in earlier experiments.",
            "Prepared CSVs do not establish patient independence.",
            "Waveform evaluation does not measure real-photo accuracy.",
        ],
    }
    save_json(output / "manifest.json", manifest)
    validation_probabilities = predict_cnn(model, data["X_train"][validation], "cpu")
    validation_metrics = report_evaluation(output, f"{architecture}_validation", data["y_train"][validation],
                                           validation_probabilities, partition="validation")
    test_probabilities = predict_cnn(model, data["X_test"], "cpu")
    test_metrics = report_evaluation(output, f"{architecture}_test", data["y_test"],
                                     test_probabilities, partition="existing test benchmark")
    if file_hash(model_path) != checkpoint_hash:
        raise ValueError("The checkpoint changed during evaluation; discard this incomplete evaluation.")
    np.savez_compressed(output / "probabilities.npz", validation=validation_probabilities,
                        test=test_probabilities, y_validation=data["y_train"][validation], y_test=data["y_test"])
    manifest.update(status="complete", validation_accuracy=validation_metrics["accuracy"],
                    validation_macro_f1=validation_metrics["macro_f1"],
                    test_accuracy=test_metrics["accuracy"], test_macro_f1=test_metrics["macro_f1"])
    save_json(output / "manifest.json", manifest)
    print(f"Validation: accuracy={validation_metrics['accuracy']:.4%}; macro F1={validation_metrics['macro_f1']:.4f}")
    print(f"Existing test benchmark: accuracy={test_metrics['accuracy']:.4%}; macro F1={test_metrics['macro_f1']:.4f}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed training run containing its checkpoint and split.")
    parser.add_argument("--data", type=Path, default=ROOT / "processed/mitbih.npz")
    parser.add_argument("--output", type=Path, required=True, help="New separate evaluation directory.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    try:
        evaluate(args.run, args.data, args.output, args.threads)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
