"""Train a class-weighted CNN or residual ECG model with validation selection."""
import argparse
import importlib.metadata
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from ecg_pipeline import (ARCHITECTURE_VERSION, CLASS_CODES, LENGTH, MODEL_ARCHITECTURES,
                          PREPROCESSING, ROOT, choose_device, create_model,
                          file_hash, load_checkpoint, load_dataset, predict_cnn,
                          report_evaluation, save_json, seed_everything, split_training)


def experiment_split(data, seed, source, dataset_sha256):
    """Reuse a verified partition; source identity and subject separation matter."""
    if source is None:
        return split_training(data, seed)
    source = Path(source)
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest.get("dataset_sha256") != dataset_sha256:
        raise ValueError("Saved split belongs to a different dataset hash.")
    with np.load(source / "split.npz", allow_pickle=False) as saved:
        train, val = saved["train"], saved["validation"]
    count = len(data["y_train"])
    for indices in (train, val):
        if (indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu"
                or np.any(indices < 0) or np.any(indices >= count)):
            raise ValueError("Saved split indices must be nonempty integer arrays within training bounds.")
    combined = np.concatenate([train, val])
    if len(combined) != count or not np.array_equal(np.sort(combined), np.arange(count)):
        raise ValueError("Saved split must cover every training row exactly once without overlap.")
    if set(np.unique(data["y_train"][train])) != set(range(len(CLASS_CODES))):
        raise ValueError("Saved training split must contain all five classes.")
    if "groups_train" in data and set(data["groups_train"][train]) & set(data["groups_train"][val]):
        raise ValueError("Patient leakage in saved validation split.")
    protocol = "patient-separated train/validation/test" if "groups_train" in data else (
        "supplied CSV test split; stratified beat-level validation; patient independence unverified")
    return train.astype(np.int64), val.astype(np.int64), protocol


def training_class_weights(counts, power=1.0):
    """Temper inverse-frequency weighting using optimization-fold counts only."""
    counts = np.asarray(counts)
    if (counts.shape != (len(CLASS_CODES),) or not np.isfinite(counts).all()
            or np.any(counts <= 0)):
        raise ValueError("Positive training counts are required for all five classes.")
    if not np.isfinite(power) or not 0 <= power <= 1:
        raise ValueError("Class-weight power must be between zero and one.")
    return (counts.sum() / (len(CLASS_CODES) * counts)) ** power


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "processed/mitbih.npz")
    parser.add_argument("--architecture", choices=MODEL_ARCHITECTURES, default="cnn")
    parser.add_argument("--output", type=Path, help="New/empty run directory; defaults depend on architecture.")
    parser.add_argument("--split-from", type=Path, help="Reuse split.npz from this run after checking its dataset hash.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--class-weight-power", type=float, default=1.0,
                        help="Exponent for training-derived inverse-frequency weights: 0 is unweighted, 1 preserves the original loss.")
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--minimum-learning-rate", type=float, default=0.00001)
    parser.add_argument("--dropout", type=float,
                        help="Head dropout: defaults to 0.1 for SE-ResNet, 0.3 otherwise; the legacy CNN is fixed at 0.3.")
    parser.add_argument("--base-channels", type=int, choices=[16, 32],
                        help="SE-ResNet stem width; defaults to 32. Applies only to se_resnet1d.")
    parser.add_argument("--pool-bins", type=int, choices=[1, 4],
                        help="SE-ResNet temporal pooling bins; defaults to 4. Applies only to se_resnet1d.")
    parser.add_argument("--gradient-clip", type=float, default=0.0,
                        help="Maximum gradient norm; zero disables clipping.")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--validation-only", action="store_true", help="Do not predict or evaluate on the test partition.")
    evaluation.add_argument("--evaluate-test", action="store_true", help="Evaluate the frozen checkpoint on the existing test benchmark. ResNet otherwise uses validation only.")
    args = parser.parse_args()
    if args.dropout is None:
        args.dropout = 0.1 if args.architecture == "se_resnet1d" else 0.3
    if args.architecture != "se_resnet1d" and (args.base_channels is not None or args.pool_bins is not None):
        parser.error("--base-channels and --pool-bins apply only to se_resnet1d.")
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("Epochs, patience, batch size, and threads must be positive.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if not np.isfinite(args.class_weight_power) or not 0 <= args.class_weight_power <= 1:
        parser.error("Class-weight power must be between zero and one.")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Weight decay must be finite and nonnegative.")
    if not np.isfinite(args.gradient_clip) or args.gradient_clip < 0:
        parser.error("Gradient clipping must be finite and nonnegative.")
    if not np.isfinite(args.minimum_learning_rate) or args.minimum_learning_rate < 0:
        parser.error("Minimum learning rate must be finite and nonnegative.")
    if args.scheduler == "cosine" and args.minimum_learning_rate > args.learning_rate:
        parser.error("Cosine minimum learning rate must not exceed the initial learning rate.")
    if not np.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        parser.error("Dropout must be between zero (inclusive) and one (exclusive).")
    if args.architecture == "cnn" and args.dropout != 0.3:
        parser.error("The legacy CNN uses fixed dropout 0.3; --dropout applies to ResNet.")
    if args.output is None:
        args.output = ROOT / ("models/csv" if args.architecture == "cnn" else f"models/deep/{args.architecture}_seed{args.seed}")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output directory already contains files. Choose a new --output to preserve the previous experiment.")
    evaluate_test = args.evaluate_test or (args.architecture == "cnn" and not args.validation_only)
    name = args.architecture
    checkpoint_path = args.output / f"{name}.pt"
    model_config = {} if name == "cnn" else {"dropout": args.dropout}
    if name == "se_resnet1d":
        model_config.update(base_channels=args.base_channels if args.base_channels is not None else 32,
                            pool_bins=args.pool_bins if args.pool_bins is not None else 4)
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    try:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device auto or cpu.")
        if args.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("Apple MPS is unavailable; use --device auto or cpu.")
        device = choose_device(args.device)
        data = load_dataset(args.data)
        dataset_sha256 = file_hash(args.data)
        train, val, protocol = experiment_split(data, args.seed, args.split_from, dataset_sha256)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "split.npz", train=train, validation=val)
    counts = np.bincount(data["y_train"][train], minlength=5)
    weights = training_class_weights(counts, args.class_weight_power)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "dataset_sha256": dataset_sha256, "protocol": protocol,
        "architecture": name, "architecture_version": ARCHITECTURE_VERSION,
        "model_config": model_config, "split_from": str(args.split_from.resolve()) if args.split_from else None,
        "test_evaluated": False, "evaluation_requested": "test" if evaluate_test else "validation_only",
        "status": "training",
        "train_count": len(train), "validation_count": len(val), "test_count": len(data["y_test"]),
        "train_class_counts": counts.tolist(),
        "validation_class_counts": np.bincount(data["y_train"][val], minlength=5).tolist(),
        "test_class_counts": np.bincount(data["y_test"], minlength=5).tolist(),
        "class_weights": weights.tolist(), "class_codes": CLASS_CODES,
        "input_length": LENGTH, "preprocessing": PREPROCESSING,
        "device": str(device), "epochs_requested": args.epochs, "patience": args.patience,
        "batch_size": args.batch_size, "threads": args.threads,
        "optimizer": "AdamW" if args.optimizer == "adamw" else "Adam",
        "learning_rate": args.learning_rate, "class_weight_power": args.class_weight_power,
        "weight_decay": args.weight_decay, "scheduler": args.scheduler,
        "minimum_learning_rate": args.minimum_learning_rate if args.scheduler == "cosine" else None,
        "gradient_clip": args.gradient_clip,
        "versions": {name: importlib.metadata.version(name) for name in
                     ["torch", "numpy", "scikit-learn"]},
    }
    for split in ["train", "test"]:
        if f"groups_{split}" in data:
            manifest[f"patient_groups_{split}"] = np.unique(data[f"groups_{split}"]).tolist()
    if "groups_train" in data:
        manifest["patient_groups_validation"] = np.unique(data["groups_train"][val]).tolist()
        manifest["patient_groups_train"] = np.unique(data["groups_train"][train]).tolist()
    loader = DataLoader(TensorDataset(torch.from_numpy(data["X_train"][train]).unsqueeze(1),
                                     torch.from_numpy(data["y_train"][train])),
                        batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    model = create_model(name, model_config).to(device)
    manifest["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    save_json(args.output / "manifest.json", manifest)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer_type = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.minimum_learning_rate)
        if args.scheduler == "cosine" else None)
    best, stale, history = -1.0, 0, []
    started = time.monotonic()
    print(f"Architecture: {name}; parameters: {manifest['parameter_count']:,}; device: {device}; protocol: {protocol}", flush=True)
    print("Selection: validation macro F1. Test evaluation: " + ("enabled" if evaluate_test else "deferred"), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        learning_rate = optimizer.param_groups[0]["lr"]
        loss_sum = 0.0
        denominator = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            if args.gradient_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            batch_weight = float(criterion.weight[y].sum())
            loss_sum += float(loss.detach()) * batch_weight
            denominator += batch_weight
        probabilities = predict_cnn(model, data["X_train"][val], device)
        predicted = probabilities.argmax(1)
        precision, recall, class_f1, _ = precision_recall_fscore_support(
            data["y_train"][val], predicted, labels=range(len(CLASS_CODES)), zero_division=0)
        score = float(class_f1.mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / denominator, "validation_macro_f1": score,
                        "validation_accuracy": float(np.mean(predicted == data["y_train"][val])),
                        "validation_macro_precision": float(precision.mean()),
                        "validation_macro_recall": float(recall.mean()),
                        "validation_s_f1": float(class_f1[CLASS_CODES.index("S")]),
                        "validation_f_f1": float(class_f1[CLASS_CODES.index("F")]),
                        "learning_rate": learning_rate})
        print(f"Epoch {epoch:02d}: loss={history[-1]['train_loss']:.4f}, val macro F1={score:.4f}, "
              f"val accuracy={history[-1]['validation_accuracy']:.4f}, lr={learning_rate:.6f}", flush=True)
        if score > best:
            best, stale = score, 0
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "architecture": name, "architecture_version": ARCHITECTURE_VERSION,
                        "model_config": model_config,
                        "class_codes": CLASS_CODES, "input_length": LENGTH,
                        "epoch": epoch, "validation_macro_f1": best, "protocol": protocol,
                        "dataset_sha256": manifest["dataset_sha256"], "preprocessing": PREPROCESSING},
                       checkpoint_path)
        else:
            stale += 1
        if scheduler is not None:
            scheduler.step()
        save_json(args.output / "history.json", history)
        if stale >= args.patience:
            break
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    val_probs = predict_cnn(model, data["X_train"][val], device)
    val_result = report_evaluation(args.output, f"{name}_validation", data["y_train"][val], val_probs, partition="validation")
    probabilities = {"validation": val_probs}
    result = None
    if evaluate_test:
        test_probs = predict_cnn(model, data["X_test"], device)
        probabilities["test"] = test_probs
        result = report_evaluation(args.output, name, data["y_test"], test_probs)
        manifest["test_evaluated"] = True
    np.savez_compressed(args.output / f"{name}_probabilities.npz", **probabilities)
    manifest.update(best_epoch=checkpoint["epoch"], best_validation_macro_f1=best,
                    epochs_completed=len(history), elapsed_seconds=time.monotonic() - started,
                    validation_accuracy=val_result["accuracy"],
                    validation_macro_precision=val_result["per_class"]["macro avg"]["precision"],
                    validation_macro_recall=val_result["per_class"]["macro avg"]["recall"],
                    validation_s_f1=val_result["per_class"]["S"]["f1-score"],
                    validation_f_f1=val_result["per_class"]["F"]["f1-score"], status="complete")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([h["epoch"] for h in history], [h["train_loss"] for h in history])
    axes[0].set(ylabel="Weighted cross entropy", xlabel="Epoch", title="Training loss")
    axes[1].plot([h["epoch"] for h in history], [h["validation_macro_f1"] for h in history])
    axes[1].set(ylabel="Macro F1", xlabel="Epoch", title="Validation (checkpoint selection)")
    fig.tight_layout()
    fig.savefig(args.output / "learning_curves.png", dpi=150)
    plt.close(fig)
    save_json(args.output / "manifest.json", manifest)
    print(f"Best epoch {checkpoint['epoch']}; validation accuracy={val_result['accuracy']:.4f}, macro F1={val_result['macro_f1']:.4f}", flush=True)
    if result is not None:
        print(f"Existing test benchmark: accuracy={result['accuracy']:.4f}, macro F1={result['macro_f1']:.4f}", flush=True)
    else:
        print("Test predictions deferred; all reported scores are validation results.", flush=True)


if __name__ == "__main__":
    main()
