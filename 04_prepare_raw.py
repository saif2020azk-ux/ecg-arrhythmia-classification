"""Prepare patient-grouped MIT-BIH data; --download explicitly retrieves WFDB files.

Reference annotations supply beat locations. This does not evaluate R-peak detection.
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.model_selection import StratifiedGroupKFold
import wfdb

from ecg_pipeline import ROOT, save_json, split_training

RECORDS = ["100", "101", "103", "105", "106", "108", "109", "111", "112", "113", "114",
           "115", "116", "117", "118", "119", "121", "122", "123", "124", "200", "201",
           "202", "203", "205", "207", "208", "209", "210", "212", "213", "214", "215",
           "219", "220", "221", "222", "223", "228", "230", "231", "232", "233", "234"]
SYMBOL_TO_CLASS = {symbol: label for label, symbols in enumerate(
    [("N", "L", "R", "e", "j"), ("A", "a", "J", "S"), ("V", "E"), ("F",), ("/", "f", "Q")])
                   for symbol in symbols}


def download_records(directory):
    """Bounded-time, checksum-verified downloads, at most two connections."""
    base = "https://physionet.org/files/mitdb/1.0.0/"
    with urlopen(base + "SHA256SUMS.txt", timeout=30) as response:
        checksums = {name.removeprefix("./"): digest for digest, name in
                     (line.split() for line in response.read().decode().splitlines() if line.strip())}

    def fetch(filename):
        target = directory / filename
        expected = checksums[filename]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            return
        print(f"Downloading {filename}", flush=True)
        for attempt in range(2):
            try:
                with urlopen(base + filename, timeout=30) as response:
                    content = response.read()
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch: {filename}")
                target.write_bytes(content)
                return
            except (OSError, ValueError):
                if attempt == 1:
                    raise
    files = [f"{record}.{extension}" for record in RECORDS for extension in ["hea", "dat", "atr"]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "ECG_Signals_Dataset/raw_mitbih")
    parser.add_argument("--output", type=Path, default=ROOT / "processed/mitbih_patient.npz")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose another --output to preserve it.")
    if args.download:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        download_records(args.raw_dir)
    missing = [record for record in RECORDS if not all(
        (args.raw_dir / f"{record}.{ext}").exists() for ext in ["hea", "dat", "atr"])]
    if missing:
        parser.error(f"Missing {len(missing)} records. Place WFDB files in --raw-dir or explicitly use --download.")
    beats, labels, groups, intervals, record_ids = [], [], [], [], []
    skipped = {}
    for record_id in RECORDS:
        record = wfdb.rdrecord(str(args.raw_dir / record_id))
        annotation = wfdb.rdann(str(args.raw_dir / record_id), "atr")
        if "MLII" not in record.sig_name:
            raise ValueError(f"Record {record_id} lacks MLII; do not silently mix leads.")
        signal = record.p_signal[:, record.sig_name.index("MLII")]
        fs = record.fs
        if not np.isfinite(signal).all():
            raise ValueError(f"Nonfinite values in record {record_id}.")
        filtered = sosfiltfilt(butter(4, [0.5, 40], btype="bandpass", fs=fs, output="sos"), signal)
        selected = [(int(sample), SYMBOL_TO_CLASS[symbol]) for sample, symbol in
                    zip(annotation.sample, annotation.symbol) if symbol in SYMBOL_TO_CLASS]
        before, after = round(0.25 * fs), round(0.45 * fs)
        for i in range(1, len(selected) - 1):
            peak, label = selected[i]
            if peak < before or peak + after > len(signal):
                continue
            window = filtered[peak - before:peak + after]
            beat = resample_poly(window, 187, len(window))
            span = np.ptp(beat)
            if span < 1e-8:
                continue
            beats.append(((beat - beat.min()) / span).astype(np.float32))
            labels.append(label)
            # PhysioNet documents 201 and 202 as recordings of the same subject.
            groups.append("201" if record_id == "202" else record_id)
            record_ids.append(record_id)
            intervals.append([(peak - selected[i - 1][0]) / fs, (selected[i + 1][0] - peak) / fs])
        skipped[record_id] = sorted(set(annotation.symbol) - set(SYMBOL_TO_CLASS))
        print(f"Prepared record {record_id}", flush=True)
    x, y, group = np.array(beats), np.array(labels, dtype=np.int64), np.array(groups)
    rr, ids = np.array(intervals, dtype=np.float32), np.array(record_ids)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    train, test = next(splitter.split(x, y, group))
    data = {"X_train": x[train], "y_train": y[train], "X_test": x[test], "y_test": y[test],
            "groups_train": group[train], "groups_test": group[test],
            "rr_train": rr[train], "rr_test": rr[test],
            "records_train": ids[train], "records_test": ids[test]}
    split_training(data, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    save_json(args.output.with_suffix(".json"), {
        "source": "https://physionet.org/content/mitdb/1.0.0/", "seed": args.seed,
        "records": RECORDS, "excluded_paced_records": ["102", "104", "107", "217"],
        "lead": "MLII", "filter": "fourth-order 0.5–40 Hz Butterworth, forward/backward (offline)",
        "window_seconds": [-0.25, 0.45], "resampled_length": 187,
        "normalization": "per-beat min-max after filtering and resampling",
        "segmentation": "reference annotation peaks; first/last annotated beats omitted for RR features",
        "rr_features": "previous and next annotated-beat intervals in seconds (offline)",
        "symbol_to_class": SYMBOL_TO_CLASS,
        "patient_grouping": "record IDs as subject proxies; 201 and 202 merged as one subject",
        "split": "first fold of 5-fold StratifiedGroupKFold, shuffle=True; repeated within training for validation",
        "train_groups": sorted(set(group[train])), "test_groups": sorted(set(group[test])),
        "train_class_counts": np.bincount(y[train], minlength=5).tolist(),
        "test_class_counts": np.bincount(y[test], minlength=5).tolist(),
        "ignored_nonbeat_annotation_symbols": skipped,
    })
    print(f"Saved {len(train):,} training and {len(test):,} test beats to {args.output}")


if __name__ == "__main__":
    main()
