"""Validate raw preprocessing using locally generated WFDB fixtures, no downloads."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import wfdb

from ecg_pipeline import ROOT, load_dataset, split_training

spec = importlib.util.spec_from_file_location('raw_preparation', ROOT / '04_prepare_raw.py')
raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)


class RawPreprocessingTests(unittest.TestCase):
    def test_wfdb_preprocessing_and_same_subject_grouping(self):
        records = ['100', '101', '103', '105', '106', '108', '109', '111', '201', '202']
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for number, record in enumerate(records):
                fs = 360 if number % 2 else 500
                t = np.arange(12 * fs) / fs
                lead = np.sin(2 * np.pi * 1.2 * t) + 0.2 * np.sin(2 * np.pi * 12 * t)
                wfdb.wrsamp(record, fs=fs, units=['mV', 'mV'], sig_name=['V1', 'MLII'],
                            p_signal=np.column_stack([lead * 0.3, lead]), fmt=['16', '16'], write_dir=directory)
                peaks = np.arange(1, 12) * fs
                wfdb.wrann(record, 'atr', sample=peaks, symbol=[['N', 'A', 'V', 'F', 'Q'][i % 5] for i in range(len(peaks))],
                           write_dir=directory)
            output = base / 'data.npz'
            with patch.object(raw, 'RECORDS', records), patch('sys.argv', [
                    '04_prepare_raw.py', '--raw-dir', directory, '--output', str(output)]), redirect_stdout(io.StringIO()):
                raw.main()
            data = load_dataset(output)
            train, val, protocol = split_training(data, 42)
            self.assertIn('patient-separated', protocol)
            self.assertFalse(set(data['groups_train']) & set(data['groups_test']))
            self.assertFalse(set(data['groups_train'][train]) & set(data['groups_train'][val]))
            self.assertNotIn('202', set(data['groups_train']) | set(data['groups_test']))
            self.assertIn('201', set(data['groups_train']) | set(data['groups_test']))
            self.assertEqual(data['X_train'].shape[1], 187)
            self.assertTrue(np.all(data['rr_train'] > 0))
            metadata = json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(metadata['lead'], 'MLII')


if __name__ == '__main__':
    unittest.main()
