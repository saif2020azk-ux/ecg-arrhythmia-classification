import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg_pipeline import (CLASS_CODES, ECGCNN, PREPROCESSING, create_model, extract_features, load_checkpoint,
                          load_dataset, metrics, parse_uploaded_csv, predict_cnn,
                          split_training, validate_arrays)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.beat = np.linspace(0, 1, 187, dtype=np.float32)

    def test_dataset_rows_preserve_first_beat_and_strip_only_label(self):
        rows = np.column_stack([np.stack([self.beat, self.beat[::-1]]), [0, 4]])
        text = pd.DataFrame(rows).to_csv(index=False, header=False)
        parsed = parse_uploaded_csv(io.StringIO(text))
        np.testing.assert_allclose(parsed, rows[:, :187])
        self.assertEqual(parsed.shape, (2, 187))

    def test_unlabelled_dataset_row(self):
        text = pd.DataFrame([self.beat]).to_csv(index=False, header=False)
        np.testing.assert_allclose(parse_uploaded_csv(io.StringIO(text))[0], self.beat)

    def test_time_amplitude_header_and_order(self):
        for columns in [('time', 'amplitude'), ('amplitude', 'time')]:
            frame = pd.DataFrame({'time': np.arange(187) / 125, 'amplitude': self.beat})
            text = frame[list(columns)].to_csv(index=False)
            np.testing.assert_allclose(parse_uploaded_csv(io.StringIO(text))[0], self.beat)

    def test_invalid_signals_are_rejected(self):
        cases = [np.zeros((1, 187)), np.ones((1, 188)) * 0.5,
                 np.ones((1, 186)), np.full((1, 187), np.inf),
                 np.full((1, 187), 2.0)]
        for array in cases:
            with self.subTest(shape=array.shape), self.assertRaises(ValueError):
                parse_uploaded_csv(io.StringIO(pd.DataFrame(array).to_csv(index=False, header=False)))

    def test_invalid_time_and_missing_amplitude(self):
        for time in [np.zeros(187), np.arange(187)[::-1], np.arange(187)**2]:
            with self.assertRaises(ValueError):
                parse_uploaded_csv(io.StringIO(pd.DataFrame({'time': time, 'amplitude': self.beat}).to_csv(index=False)))
        with self.assertRaises(ValueError):
            parse_uploaded_csv(io.StringIO('time,amplitude\n0,0.2\n1,\n'))

    def test_fractional_labels_not_silently_truncated(self):
        with self.assertRaises(ValueError):
            validate_arrays(self.beat[None], np.array([1.5]))


class EvaluationTests(unittest.TestCase):
    def test_macro_f1_includes_missed_rare_classes(self):
        y = np.array([0, 0, 0, 1, 2, 3, 4])
        p = np.zeros((len(y), 5))
        p[:, 0] = 1
        result = metrics(y, p)
        self.assertAlmostEqual(result['accuracy'], 3/7)
        self.assertAlmostEqual(result['macro_f1'], 0.12)
        self.assertEqual(result['per_class']['F']['recall'], 0)

    def test_bad_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            metrics(np.array([0]), np.zeros((1, 5)))

    def test_patient_overlap_rejected(self):
        x = np.zeros((5, 187), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'leaky.npz'
            np.savez(path, X_train=x, y_train=np.arange(5), X_test=x,
                     y_test=np.arange(5), groups_train=np.array(['a']*5), groups_test=np.array(['a']*5))
            with self.assertRaisesRegex(ValueError, 'leakage'):
                load_dataset(path)

    def test_group_split_keeps_subjects_together(self):
        y = np.tile(np.arange(5), 10)
        groups = np.repeat(np.arange(10), 5)
        data = {'y_train': y, 'groups_train': groups}
        train, val, _ = split_training(data, 42)
        self.assertFalse(set(groups[train]) & set(groups[val]))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(len(train) + len(val), len(y))

    def test_checkpoint_reload_preserves_probabilities_and_class_order(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        model = ECGCNN().eval()
        x = np.random.default_rng(1).random((3, 187), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save({'state_dict': model.state_dict(), 'class_codes': CLASS_CODES, 'input_length': 187}, path)
            loaded, _ = load_checkpoint(path)
            expected = predict_cnn(model, x, torch.device('cpu'))
            actual = predict_cnn(loaded, x, torch.device('cpu'))
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(actual.sum(1), 1, atol=1e-6)

    def test_feature_extraction_handles_flat_inputs_and_optional_rr(self):
        x = np.zeros((2, 187), dtype=np.float32)
        plain, names = extract_features(x)
        with_rr, rr_names = extract_features(x, np.ones((2, 2)))
        self.assertTrue(np.isfinite(plain).all())
        self.assertEqual(with_rr.shape[1], plain.shape[1] + 3)
        self.assertEqual(len(names), plain.shape[1])
        self.assertEqual(len(rr_names), with_rr.shape[1])

    def test_checkpoint_rejects_unknown_architecture_version_and_preprocessing(self):
        model = create_model('resnet1d')
        base = {'state_dict': model.state_dict(), 'class_codes': CLASS_CODES, 'input_length': 187,
                'architecture': 'resnet1d', 'architecture_version': 1,
                'model_config': {'dropout': .3}, 'preprocessing': PREPROCESSING}
        invalid = [dict(architecture='unknown'), dict(architecture_version=2),
                   dict(preprocessing='unsupported input contract'),
                   dict(model_config={'num_classes': 2}), dict(model_config={'dropout': float('nan')}),
                   dict(class_codes=list(reversed(CLASS_CODES))),
                   dict(score_temperature=0), dict(score_temperature=float('nan')),
                   dict(score_temperature=True)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.pt'
            for overrides in invalid:
                with self.subTest(overrides=overrides):
                    torch.save(dict(base, **overrides), path)
                    with self.assertRaises(ValueError):
                        load_checkpoint(path)

    def test_temperature_preserves_predictions_and_softens_scores(self):
        model = create_model('resnet1d').eval()
        x = np.random.default_rng(31).random((4,187),dtype=np.float32)
        original = predict_cnn(model,x,'cpu')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'calibrated.pt'
            torch.save({'state_dict':model.state_dict(),'class_codes':CLASS_CODES,'input_length':187,
                        'architecture':'resnet1d','architecture_version':1,'model_config':{},
                        'score_temperature':2.5},path)
            loaded,_ = load_checkpoint(path)
            adjusted = predict_cnn(loaded,x,'cpu')
        np.testing.assert_array_equal(original.argmax(1),adjusted.argmax(1))
        np.testing.assert_allclose(adjusted.sum(1),1,atol=1e-6)
        self.assertTrue((adjusted.max(1) < original.max(1)).all())


if __name__ == '__main__':
    unittest.main()
