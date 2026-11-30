"""Fit scalar temperature on validation logits; freeze before benchmark audit."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
import torch

from ecg_pipeline import ROOT, file_hash, load_checkpoint, report_evaluation, save_json


def probabilities(logits, temperature=1):
    z = np.asarray(logits, dtype=np.float64) / temperature
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def reliability(y, logits, temperature=1):
    z = np.asarray(logits, dtype=np.float64) / temperature
    p = probabilities(logits, temperature)
    confidence = p.max(1)
    correct = p.argmax(1) == y
    ece = 0.
    for lo, hi in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        mask = (confidence >= lo) & (confidence < hi if hi < 1 else confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return {"nll": float((logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean()),
            "brier": float(np.mean(np.sum((p - np.eye(5)[y])**2, axis=1))),
            "ece_15_bins": float(ece), "accuracy": float(correct.mean())}


def collect_logits(model, x):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[start:start+512]).unsqueeze(1)).numpy()
                               for start in range(0, len(x), 512)])


def calibrate(run, output):
    if output.exists():
        raise ValueError("Choose a new output directory to preserve earlier runs.")
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError("Calibration requires a completed training run.")
    architecture = manifest['architecture']
    source = run / f'{architecture}.pt'
    model, checkpoint = load_checkpoint(source)
    if (file_hash(ROOT/'processed/mitbih.npz') != manifest['dataset_sha256']
            or checkpoint['dataset_sha256'] != manifest['dataset_sha256']):
        raise ValueError("The calibration dataset does not match the trained checkpoint.")
    torch.set_num_threads(2)
    with np.load(ROOT/'processed/mitbih.npz', allow_pickle=False) as data, np.load(run/'split.npz', allow_pickle=False) as split:
        x = data['X_train'][split['validation']]
        y = data['y_train'][split['validation']]
    logits = collect_logits(model, x)
    fit, audit = train_test_split(np.arange(len(y)), test_size=.5, stratify=y, random_state=2026)
    def loss(t):
        return reliability(y[fit], logits[fit], t)['nll']
    fitted = minimize_scalar(loss, bounds=(.5, 5), method='bounded')
    if not fitted.success:
        raise ValueError("Temperature fitting did not converge.")
    temperature = float(fitted.x)
    before = reliability(y[audit], logits[audit])
    after = reliability(y[audit], logits[audit], temperature)
    if after['nll'] >= before['nll'] or after['brier'] > before['brier']:
        raise ValueError("Calibration did not improve audit NLL and Brier score; source model retained.")
    calibrated = probabilities(logits, temperature)
    assert np.array_equal(calibrated.argmax(1), logits.argmax(1))
    output.mkdir(parents=True)
    for name in ['split.npz','history.json','learning_curves.png']:
        shutil.copy2(run/name, output/name)
    record = {'method':'scalar temperature scaling', 'temperature':temperature,
              'fit_count':len(fit), 'audit_count':len(audit), 'split_seed':2026,
              'source_checkpoint_sha256':file_hash(source), 'audit_before':before,'audit_after':after,
              'limitations':'Both partitions come from validation data already used for checkpoint selection. This is not pristine holdout or photo calibration.'}
    checkpoint['score_temperature'] = temperature
    checkpoint['score_calibration'] = record
    torch.save(checkpoint, output/f'{architecture}.pt')
    manifest.update(score_temperature=temperature, score_calibration=record,
                    source_training_run=str(run.relative_to(ROOT)), calibration_created_utc=datetime.now(timezone.utc).isoformat())
    save_json(output/'manifest.json', manifest)
    save_json(output/'calibration.json', record)
    np.savez_compressed(output/'calibration_split.npz', fit=fit, audit=audit)
    np.savez_compressed(output/f'{architecture}_probabilities.npz', validation=calibrated)
    report_evaluation(output,f'{architecture}_validation',y,calibrated,partition='validation')
    print(json.dumps(record,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    calibrate(args.run.resolve(),args.output.resolve())
