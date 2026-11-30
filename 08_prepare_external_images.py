"""Prepare four source ECG image crops and record actual app-path predictions.

No training or outcome-based image selection occurs here. Sources and geometric
crops are fixed in external_sources.json. Default execution is fully offline.
"""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from ecg_confidence import review_flags
from ecg_image import convert_ecg_image, read_ecg_image
from ecg_pipeline import APP_MODEL_PATH, CLASS_CODES, ROOT, load_checkpoint, predict_cnn

DEMO = ROOT / 'testing samples/teacher demo'
ORIGINALS = DEMO / 'external originals'
REPORT = ROOT / 'reports/image_import'
SPEC = DEMO / 'external_sources.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(spec):
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    for row in spec['examples'] + [spec['licence_file']]:
        path = ORIGINALS / row['original_filename']
        if not path.exists():
            request = urllib.request.Request(row['download_url'], headers={'User-Agent': 'ECGStudentResearch/1.0'})
            with urllib.request.urlopen(request, timeout=60) as response:
                contents = response.read(16 * 1024 * 1024 + 1)
            if len(contents) > 16 * 1024 * 1024:
                raise ValueError('Source image exceeds the download limit.')
            if hashlib.sha256(contents).hexdigest() != row['original_sha256']:
                raise ValueError(f'Source image changed: {path.name}; inspect before updating provenance.')
            path.write_bytes(contents)
        if digest(path) != row['original_sha256']:
            raise ValueError(f'Original file hash mismatch: {path.name}')


def prepare(row):
    original_path = ORIGINALS / row['original_filename']
    if digest(original_path) != row['original_sha256']:
        raise ValueError(f'Original file hash mismatch: {original_path.name}')
    with Image.open(original_path) as opened:
        original = ImageOps.exif_transpose(opened).convert('RGB')
    if list(original.size) != row['original_size']:
        raise ValueError('Source image dimensions do not match the fixed crop coordinates.')
    crop = original.crop(tuple(row['crop_xyxy']))
    rgb = np.asarray(crop, dtype=np.float32)
    # Fixed photometric preparation preserves geometry and the original trace.
    # It compensates scanner tint and makes thin anti-aliased ink visible.
    white = np.percentile(rgb, 99, axis=(0, 1))
    if np.any(white <= 0):
        raise ValueError('Source crop cannot be white-balanced.')
    rgb = np.clip(rgb * (255 / white), 0, 255)
    rgb = np.clip(255 - 1.7 * (255 - rgb), 0, 255)
    prepared = Image.fromarray(rgb.astype(np.uint8))
    metadata = PngInfo()
    metadata.add_text('ECGPaperSpeed', '25')  # Visible 25 mm/s in each original.
    # Deliberately no ECGInputFormat tag: these remain paper strips, not fake
    # prepared-heartbeat plots. No diagnosis or category is in the PNG metadata.
    destination = DEMO / f"example_{row['number']:02d}.png"
    prepared.save(destination, pnginfo=metadata)
    return destination, white.tolist()


def write_guide(spec, evaluation):
    lines = ['# External ECG images: examples 07–10', '',
             'These four images come from published ECG image files in the '
             '[PhysioNet eye-tracking ECG dataset](https://physionet.org/content/eye-tracking-ecg/1.0.0/). '
             'They are not plots generated from this project’s training/test arrays. '
             'They are existing ECG printout images, not a new phone-photograph validation cohort.', '',
             'The user requested that the difficult fifth candidate be omitted. Four usable crops are retained; '
             'selection used source description and extraction feasibility, never agreement with a target class.', '',
             '## Upload', '',
             'Choose **ECG image** and upload `example_07.png` through `example_10.png` with default settings. '
             'Keep the automatic paper-image route. Do not select **Prepared heartbeat plot (demo)** for these files.', '',
             'Each image contains one selected lead segment. The app can extract several beats and can assign '
             'different predictions to different beats. Use the heartbeat selector to inspect all extracted windows.', '',
             '## Actual results with the active model', '',
             '| File | Published recording condition | Selected lead | Extracted beats | Predicted counts | Review flags |',
             '|---|---|---|---:|---|---:|']
    for source, result in zip(spec['examples'], evaluation['examples']):
        counts = ', '.join(f'{c}: {n}' for c, n in result.get('prediction_counts', {}).items() if n) or result['status']
        lines.append(f"| example_{source['number']:02d}.png | {source['source_condition']} | {source['selected_lead']} | {result['beat_count']} | {counts} | {result['review_count']} |")
    lines += ['', '**These are extraction/prediction results, not an accuracy test.** '
              'The sources describe recording conditions but do not provide beat-by-beat N/S/V/F/Q annotations. '
              'No external-image accuracy, precision, recall or F1 is calculated. Source conditions are never '
              'passed to the classifier. Atrial flutter is not the same class as isolated supraventricular ectopic beats; '
              'left bundle branch block can belong to the dataset’s N grouping. A heartbeat category cannot establish '
              'the full ECG diagnosis. Even high image-derived scores can be wrong.', '',
              '## Preparation and provenance', '',
              'Original downloaded files are preserved in `external originals/`. Crops remove adjacent leads, '
              'labels, calibration pulses and page footers. Crop coordinates and selected leads were fixed by '
              'visual inspection before inference. All four use the same 99th-percentile per-channel white balance '
              'and fixed contrast factor 1.7; there is no waveform redrawing, AI generation, time-axis warping or '
              'prediction-driven crop adjustment. Each original visibly prints 25 mm/s; the PNG stores only that '
              'physical speed, without a class or prepared-beat tag. The converter detects the grid scale.', '',
              '`external_sources.json` records URLs, original hashes, licence, dimensions and native crop coordinates. '
              '`reports/image_import/external_images.json` records the checkpoint hash, all predictions, scores, '
              'review flags, detected scale and conversion details. Extracted CSVs and trace overlays are in '
              '`reports/image_import/external_images/`.', '',
              '## Attribution and licence', '',
              'Source authors: Mohammed Tahri Sqalli, Dena Al-Thani, Mohamed Elshazly and Mohammed Al-Hijji. '
              'Eye Tracking Dataset for the 12-Lead Electrocardiogram Interpretation of Medical Practitioners and Students, '
              'version 1.0.0, PhysioNet, 2022. DOI: [10.13026/gsr5-8b11](https://doi.org/10.13026/gsr5-8b11). '
              'The dataset is distributed under the [Open Data Commons Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). '
              'The original licence is retained in `external originals/PHYSIONET_LICENSE.txt`; these derived sample files '
              'retain the source attribution and applicable terms.', '']
    for row in spec['examples']:
        lines.append(f"- **example_{row['number']:02d}.png:** [{row['source_title']}]({row['download_url']}); "
                     "changes: selected-lead crop, white balance, contrast, PNG encoding.")
    lines += ['', 'Rebuild and evaluate offline:', '', '```bash', '.venv/bin/python -B 08_prepare_external_images.py', '```', '',
              'If original files are missing, download the exact pinned source versions first:', '', '```bash',
              '.venv/bin/python -B 08_prepare_external_images.py --download', '```', '']
    (DEMO / 'EXTERNAL_IMAGES.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download missing pinned originals; otherwise stay offline.')
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    if args.download:
        download(spec)
    licence = ORIGINALS / spec['licence_file']['original_filename']
    if digest(licence) != spec['licence_file']['original_sha256']:
        raise ValueError('The source licence file is missing or has changed.')
    import torch
    torch.set_num_threads(2)
    model, _ = load_checkpoint(APP_MODEL_PATH)
    checkpoint_hash = digest(APP_MODEL_PATH)
    evaluation = {'checkpoint': str(APP_MODEL_PATH.relative_to(ROOT)), 'checkpoint_sha256': checkpoint_hash,
                  'scope': 'Four crop-assisted external images; no beat-level reference labels or image accuracy/F1.',
                  'class_order': CLASS_CODES, 'reference_labels_available': False, 'examples': []}
    REPORT.mkdir(exist_ok=True)
    for row in spec['examples']:
        image, white = prepare(row)
        result = {'number': row['number'], 'image': str(image.relative_to(ROOT)), 'image_sha256': digest(image),
                  'source_condition': row['source_condition'], 'selected_lead': row['selected_lead'],
                  'white_point_rgb': white, 'beat_count': 0, 'review_count': 0}
        try:
            converted = convert_ecg_image(read_ecg_image(image.read_bytes()))
            scores = predict_cnn(model, converted.beats, 'cpu')
            labels = [CLASS_CODES[i] for i in scores.argmax(axis=1)]
            flags = review_flags(scores)
            folder = REPORT / 'external_images' / f"example_{row['number']:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            converted.trace.overlay.save(folder / 'trace_overlay.png')
            np.savetxt(folder / 'extracted_beats.csv', converted.beats, delimiter=',', fmt='%.9g')
            result.update(status='converted', beat_count=len(scores), review_count=int(flags.sum()),
                          prediction_counts={c: labels.count(c) for c in CLASS_CODES},
                          predictions=labels, scores=scores.tolist(), review_required=flags.tolist(),
                          input_format=converted.input_format, large_box_pixels=converted.grid_pixels,
                          paper_speed_mm_s=converted.paper_speed, rotation=converted.rotation,
                          automatic_bounds=list(converted.bounds), notices=list(converted.notices),
                          rr_seconds=converted.paper.rr_seconds,
                          window_samples=converted.paper.window_samples)
        except ValueError as exc:
            result.update(status='rejected', error=str(exc))
        evaluation['examples'].append(result)
        print(json.dumps({k: result[k] for k in ('number','status','beat_count','review_count')}, ensure_ascii=False), flush=True)
    if digest(APP_MODEL_PATH) != checkpoint_hash:
        raise ValueError('The checkpoint changed during evaluation.')
    (REPORT / 'external_images.json').write_text(json.dumps(evaluation, indent=2) + '\n')
    write_guide(spec, evaluation)
    if any(row['status'] != 'converted' for row in evaluation['examples']):
        raise SystemExit('Some images were rejected; see the recorded errors. No results were hidden.')


if __name__ == '__main__':
    main()
