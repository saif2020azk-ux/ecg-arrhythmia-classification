"""Shared data contracts, model, features, and reporting for ECG experiments."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parent
CLASS_CODES = ["N", "S", "V", "F", "Q"]
CLASS_NAMES = ["Normal category", "Supraventricular ectopic", "Ventricular ectopic", "Fusion", "Unclassifiable / paced"]
LENGTH = 187
PREPROCESSING = "187 normalized samples per beat; no label column in model input"
MODEL_ARCHITECTURES = ("cnn", "resnet1d", "se_resnet1d")
MODEL_DISPLAY_NAMES = {
    "cnn": "Original 1D CNN",
    "resnet1d": "Compact 1D ResNet",
    "se_resnet1d": "1D ResNet with SE attention",
}
ARCHITECTURE_VERSION = 1
APP_MODEL_PATH = ROOT / "models/deep/se_resnet1d_calibrated_seed42/se_resnet1d.pt"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_arrays(x, y):
    x = np.asarray(x, dtype=np.float32)
    labels = np.asarray(y)
    if x.ndim != 2 or x.shape[1] != LENGTH or labels.shape != (len(x),) or not len(x):
        raise ValueError("Expected nonempty X shaped (beats, 187) and y shaped (beats,).")
    if not np.isfinite(x).all() or not np.isfinite(labels).all():
        raise ValueError("Dataset contains NaN or infinite values.")
    if not np.isin(labels, range(5)).all():
        raise ValueError("Labels must be integers 0 through 4.")
    if x.min() < -1e-5 or x.max() > 1.00001:
        raise ValueError("Waveforms must already be normalized to [0, 1].")
    return x, labels.astype(np.int64)


def load_dataset(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        xt, yt = validate_arrays(archive["X_train"], archive["y_train"])
        xe, ye = validate_arrays(archive["X_test"], archive["y_test"])
        data = dict(X_train=xt, y_train=yt, X_test=xe, y_test=ye)
        for name in ["groups_train", "groups_test", "rr_train", "rr_test"]:
            if name in archive:
                data[name] = archive[name].copy()
    for suffix in ["train", "test"]:
        for prefix in ["groups", "rr"]:
            key = f"{prefix}_{suffix}"
            if key in data and len(data[key]) != len(data[f"y_{suffix}"]):
                raise ValueError(f"{key} is not aligned with the waveforms.")
        if f"rr_{suffix}" in data:
            rr = data[f"rr_{suffix}"]
            if rr.shape != (len(data[f"y_{suffix}"]), 2) or not np.isfinite(rr).all():
                raise ValueError("R-R features must be finite (beats, 2) arrays.")
    if "groups_train" in data or "groups_test" in data:
        if "groups_train" not in data or "groups_test" not in data:
            raise ValueError("Both train and test patient groups are required.")
        if set(data["groups_train"]) & set(data["groups_test"]):
            raise ValueError("Patient leakage between training and test data.")
    return data


def split_training(data, seed: int):
    y = data["y_train"]
    indices = np.arange(len(y))
    if set(np.unique(y)) != set(range(5)):
        raise ValueError("Training partition must contain all five classes.")
    if "groups_train" in data:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train, val = next(splitter.split(indices, y, data["groups_train"]))
        if set(data["groups_train"][train]) & set(data["groups_train"][val]):
            raise ValueError("Patient leakage in validation split.")
        protocol = "patient-separated train/validation/test"
    else:
        train, val = train_test_split(indices, test_size=0.2, random_state=seed, stratify=y)
        protocol = "supplied CSV test split; stratified beat-level validation; patient independence unverified"
    if set(np.unique(y[train])) != set(range(5)):
        raise ValueError("Training fold is missing a class; choose another prespecified split seed.")
    return train, val, protocol


class ECGCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        incoming = 1
        for outgoing in (32, 64, 128):
            blocks.extend([nn.Conv1d(incoming, outgoing, 5, padding=2),
                           nn.BatchNorm1d(outgoing), nn.ReLU(), nn.MaxPool1d(2)])
            incoming = outgoing
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool1d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 64),
                                        nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 5))

    def forward(self, x):
        # CrossEntropyLoss consumes logits; softmax is applied only for inference.
        return self.classifier(self.features(x))


def create_model(architecture="cnn", model_config=None):
    """Construct an explicit architecture while keeping legacy CNN weights usable."""
    if model_config is None:
        model_config = {}
    if not isinstance(model_config, dict):
        raise ValueError("Model configuration must be a dictionary.")
    if architecture == "cnn":
        if model_config:
            raise ValueError("The baseline CNN does not accept architecture overrides.")
        return ECGCNN()
    if architecture == "resnet1d":
        from ecg_models import ECGResNet1D
        if set(model_config) - {"dropout"}:
            raise ValueError("Unsupported ResNet configuration; only dropout can be overridden.")
        return ECGResNet1D(num_classes=len(CLASS_CODES), **model_config)
    if architecture == "se_resnet1d":
        from ecg_models import ECGSEResNet1D
        if set(model_config) - {"dropout", "base_channels", "pool_bins"}:
            raise ValueError("Unsupported SE ResNet configuration.")
        return ECGSEResNet1D(num_classes=len(CLASS_CODES), **model_config)
    raise ValueError(f"Unknown model architecture: {architecture!r}.")


def choose_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_cnn(model, x, device, batch_size=512):
    model.eval()
    results = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(np.asarray(x[start:start + batch_size], dtype=np.float32)).unsqueeze(1).to(device)
            temperature = getattr(model, "score_temperature", 1.0)
            results.append((model(batch) / temperature).softmax(dim=1).cpu().numpy())
    return np.concatenate(results)


def load_checkpoint(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["class_codes"] != CLASS_CODES or checkpoint["input_length"] != LENGTH:
        raise ValueError("Incompatible model class mapping or input length.")
    architecture = checkpoint.get("architecture", "cnn")
    if "architecture" in checkpoint and checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("Unsupported model architecture version.")
    if checkpoint.get("preprocessing", PREPROCESSING) != PREPROCESSING:
        raise ValueError("Incompatible model preprocessing contract.")
    model = create_model(architecture, checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    temperature = checkpoint.get("score_temperature", 1.0)
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Score temperature must be a finite positive number.")
    model.score_temperature = float(temperature)
    model.eval()
    return model, checkpoint


def extract_features(x, rr=None):
    """Morphology/statistics only; no claim that sample width measures QRS duration."""
    x = np.asarray(x, dtype=np.float32)
    diff = np.diff(x, axis=1)
    centered = x - x.mean(axis=1, keepdims=True)
    std = x.std(axis=1) + 1e-8
    spectrum = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    spectrum /= spectrum.sum(axis=1, keepdims=True) + 1e-8
    features = [x.mean(1), x.std(1), x.min(1), x.max(1), np.ptp(x, axis=1),
                np.median(x, axis=1), np.mean(x*x, axis=1),
                np.mean(np.abs(diff), axis=1), diff.max(1), diff.min(1),
                x.argmax(1) / (LENGTH - 1), (x > 0.5).mean(1), (x == 0).mean(1),
                np.mean(centered**3, axis=1) / std**3,
                np.mean(centered**4, axis=1) / std**4]
    names = ["mean", "std", "min", "max", "range", "median", "energy", "mean_abs_slope",
             "max_slope", "min_slope", "peak_position", "fraction_above_half", "zero_fraction",
             "skewness", "kurtosis"]
    for k, band in enumerate(np.array_split(np.arange(spectrum.shape[1]), 6)):
        features.append(spectrum[:, band].sum(axis=1))
        names.append(f"spectral_band_{k}")
    for k, section in enumerate(np.array_split(np.arange(LENGTH), 10)):
        features.extend([x[:, section].mean(1), x[:, section].std(1)])
        names.extend([f"section_{k}_mean", f"section_{k}_std"])
    if rr is not None:
        features.extend([rr[:, 0], rr[:, 1], rr[:, 0] / (rr[:, 1] + 1e-8)])
        names.extend(["previous_rr_seconds", "next_rr_seconds", "previous_next_rr_ratio"])
    result = np.column_stack(features).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Feature extraction produced nonfinite values.")
    return result, names


def metrics(y, probabilities):
    if probabilities.shape != (len(y), 5) or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite probabilities shaped (beats, 5).")
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-4):
        raise ValueError("Invalid class probabilities.")
    predicted = probabilities.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=range(5), average="macro", zero_division=0)),
        "per_class": classification_report(y, predicted, labels=range(5), target_names=CLASS_CODES,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, predicted, labels=range(5)).tolist(),
    }


def report_evaluation(directory: Path, name: str, y, probabilities, partition="test"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    result = metrics(y, probabilities)
    save_json(directory / f"{name}_metrics.json", result)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.array(result["confusion_matrix"]), display_labels=CLASS_CODES).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{name}: {partition} set")
    fig.tight_layout()
    fig.savefig(directory / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return result


def parse_uploaded_csv(source):
    """Accept one or more dataset rows, or exactly 187 time/amplitude samples."""
    import pandas as pd
    frame = pd.read_csv(source, header=None)
    if frame.empty:
        raise ValueError("CSV is empty.")
    first = [str(value).strip().lower() for value in frame.iloc[0]]
    if len(first) == 2 and set(first) == {"time", "amplitude"}:
        frame = frame.iloc[1:].copy()
        frame.columns = first
        time = pd.to_numeric(frame["time"], errors="raise").to_numpy(dtype=float)
        amplitude = pd.to_numeric(frame["amplitude"], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
            raise ValueError("Time must be finite and strictly increasing.")
        if len(time) != LENGTH or not np.allclose(np.diff(time), np.diff(time)[0], rtol=0.01, atol=1e-8):
            raise ValueError("Time/amplitude CSV must contain exactly 187 uniformly spaced samples of one prepared beat.")
        x = amplitude.reshape(1, -1)
    else:
        values = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        if values.shape[1] not in (LENGTH, LENGTH + 1):
            raise ValueError("Use 187 sample columns, optionally followed by a label, or a time,amplitude header.")
        if values.shape[1] == LENGTH + 1 and not np.isin(values[:, -1], range(5)).all():
            raise ValueError("Optional last column must contain class labels 0–4.")
        x = values[:, :LENGTH]
    if len(x) > 10000:
        raise ValueError("Upload at most 10,000 beats at a time.")
    x, _ = validate_arrays(x, np.zeros(len(x), dtype=np.int64))
    if np.any(np.ptp(x, axis=1) < 1e-6):
        raise ValueError("Flat signals cannot be analyzed. Provide a nonconstant prepared beat.")
    return x
