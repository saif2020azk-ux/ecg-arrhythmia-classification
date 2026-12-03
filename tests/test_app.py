"""Exercise user uploads and active ResNet inference through the Streamlit interface."""
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from ecg_pipeline import APP_MODEL_PATH, CLASS_CODES, MODEL_DISPLAY_NAMES, ROOT, file_hash, load_checkpoint, metrics, predict_cnn


@unittest.skipUnless(APP_MODEL_PATH.is_file(), 'Train the active ResNet before running app integration tests.')
class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT / 'processed/mitbih.npz', allow_pickle=False) as data:
            cls.beats = data['X_test'][100:102]
        model, checkpoint = load_checkpoint(APP_MODEL_PATH)
        assert checkpoint['architecture'] in {'resnet1d', 'se_resnet1d'}
        cls.architecture = checkpoint['architecture']
        cls.model_name = MODEL_DISPLAY_NAMES[cls.architecture]
        cls.checkpoint = checkpoint
        cls.expected = predict_cnn(model, cls.beats, 'cpu')
        cls.validation = json.loads((APP_MODEL_PATH.parent / f'{cls.architecture}_validation_metrics.json').read_text())

    def start_app(self):
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
        app.get_by_key('heartbeat_source').set_value('Upload my heartbeat').run(timeout=30)
        self.assertFalse(app.exception)
        return app

    def upload(self, app, rows):
        contents = pd.DataFrame(rows).to_csv(index=False, header=False).encode()
        app.file_uploader[0].set_value(('heartbeat.csv', contents, 'text/csv')).run(timeout=30)
        self.assertFalse(app.exception)
        return app

    def test_csv_upload_requires_input(self):
        app = self.start_app()
        self.assertEqual(app.get_by_key('heartbeat_source').value, 'Upload my heartbeat')
        self.assertEqual(len(app.file_uploader), 1)
        self.assertTrue(app.button(key='classify').disabled)
        self.assertFalse(app.metric)
        self.assertFalse(app.selectbox)  # No category is requested from the user.
        self.assertEqual(app.title[0].value, 'ECG signal studio')
        self.assertTrue(any('Your heartbeat will appear here' in element.value for element in app.info))
        self.assertIsNotNone(app.get_by_key('input_panel'))
        self.assertIsNotNone(app.get_by_key('analysis_panel'))

    def test_active_model_is_named_and_validation_results_are_separate_from_old_test_scores(self):
        app = self.start_app()
        self.assertTrue(any(f'Active model: {self.model_name}' in caption.value for caption in app.caption))
        # AppTest exposes icon-bearing expanders through its Status block type.
        evaluation = next(expander for expander in [*app.expander, *app.status]
                          if expander.label == 'Active model evaluation (validation)')
        text = '\n'.join(element.value for element in evaluation.markdown)
        self.assertIn(f"Validation accuracy: **{self.validation['accuracy']:.2%}**", text)
        self.assertIn(f"Validation macro F1: **{self.validation['macro_f1']:.4f}**", text)
        self.assertTrue(any('Image/photo accuracy is unknown' in caption.value for caption in evaluation.caption))
        self.assertEqual(evaluation.dataframe[0].value['Category'].tolist(), CLASS_CODES)
        comparison = next(expander for expander in [*app.expander, *app.status]
                          if expander.label == 'Earlier model comparison (test)')
        self.assertTrue(any('earlier CNN, tree, and voting experiments' in caption.value
                            for caption in comparison.caption))

    def test_sample_prediction_persists_and_new_input_clears_it(self):
        app = self.start_app()
        app.get_by_key('heartbeat_source').set_value('Try a sample').run(timeout=30)
        app.button(key='classify').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 1)
        self.assertTrue(app.get('bidi_component'))  # The interactive waveform is mounted.
        self.assertIn('classified as', app.success[0].value)
        first_prediction = app.success[0].value
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.success[0].value, first_prediction)
        app.selectbox(key='sample_heartbeat').set_value(1).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertFalse(app.success)

    def test_interactive_viewer_receives_the_exact_selected_model_input(self):
        app = self.upload(self.start_app(), self.beats)
        payload = json.loads(app.get('bidi_component')[0].proto.json)
        np.testing.assert_allclose(payload['signal'], self.beats[0], rtol=0, atol=0)
        app.number_input(key='preview_row').set_value(2).run(timeout=30)
        self.assertFalse(app.exception)
        payload = json.loads(app.get('bidi_component')[0].proto.json)
        np.testing.assert_allclose(payload['signal'], self.beats[1], rtol=0, atol=0)

    def benchmark_files(self, evaluation=None, **manifest_changes):
        """Supply isolated UI evidence without writing or evaluating real test data."""
        evaluation = evaluation or {'accuracy': .981, 'macro_f1': .9123}
        directory = ROOT / 'reports/deep_learning' / APP_MODEL_PATH.parent.name / 'benchmark'
        manifest = {
            'status': 'complete', 'architecture': self.checkpoint['architecture'],
            'class_codes': CLASS_CODES, 'dataset_sha256': self.checkpoint['dataset_sha256'],
            'checkpoint_epoch': self.checkpoint['epoch'], 'checkpoint_sha256': file_hash(APP_MODEL_PATH),
            'test_count': 21892, 'test_accuracy': evaluation['accuracy'], 'test_macro_f1': evaluation['macro_f1'],
        }
        manifest.update(manifest_changes)
        files = {
            directory / 'manifest.json': json.dumps(manifest),
            directory / f'{self.architecture}_test_metrics.json': json.dumps(evaluation),
        }
        original_read_text = Path.read_text

        def read_evidence(path, *args, **kwargs):
            if path in files:
                return files[path]
            return original_read_text(path, *args, **kwargs)

        return read_evidence

    def test_matching_frozen_benchmark_is_displayed_separately_from_validation(self):
        with patch.object(Path, 'read_text', self.benchmark_files()):
            app = self.start_app()
        benchmark = next(block for block in [*app.expander, *app.status]
                         if block.label == 'Active model benchmark (test)')
        text = '\n'.join(element.value for element in benchmark.markdown)
        self.assertIn('Test accuracy: **98.10%**', text)
        self.assertIn('Test macro F1: **0.9123**', text)
        self.assertTrue(any('already-inspected CSV benchmark' in element.value for element in benchmark.caption))
        validation = next(block for block in [*app.expander, *app.status]
                          if block.label == 'Active model evaluation (validation)')
        self.assertTrue(any('separately recorded test evaluation is available' in element.value
                            for element in validation.caption))
        self.assertFalse(any('has not been evaluated' in element.value for element in validation.caption))

    def test_stale_or_incomplete_frozen_benchmark_is_not_presented_as_current(self):
        for mismatch in ({'checkpoint_sha256': 'another-checkpoint'}, {'status': 'evaluating'},
                         {'dataset_sha256': 'another-dataset'}, {'test_macro_f1': .7}):
            with self.subTest(mismatch=mismatch), patch.object(Path, 'read_text', self.benchmark_files(**mismatch)):
                app = self.start_app()
            self.assertFalse(any(block.label == 'Active model benchmark (test)'
                                 for block in [*app.expander, *app.status]))
            validation = next(block for block in [*app.expander, *app.status]
                              if block.label == 'Active model evaluation (validation)')
            self.assertTrue(any('has not been evaluated' in element.value for element in validation.caption))

    def test_validation_and_test_class_details_and_confusion_charts_use_their_matching_reports(self):
        labels = np.repeat(np.arange(5), [20, 8, 12, 5, 7])
        predictions = labels.copy()
        predictions[[0, 21, 29, 42]] = [1, 0, 4, 2]
        test_evaluation = metrics(labels, np.eye(5)[predictions])
        original_chart = st.altair_chart
        with patch.object(Path, 'read_text', self.benchmark_files(test_evaluation)), \
                patch('ecg_ui.st.altair_chart', wraps=original_chart) as chart_calls:
            app = self.start_app()
        for partition, expected in [('Validation', self.validation), ('Test', test_evaluation)]:
            label = 'Active model evaluation (validation)' if partition == 'Validation' else 'Active model benchmark (test)'
            panel = next(block for block in [*app.expander, *app.status] if block.label == label)
            text = '\n'.join(element.value for element in panel.markdown)
            macro = expected['per_class']['macro avg']
            self.assertIn(f"{partition} macro precision: **{macro['precision']:.2%}**", text)
            self.assertIn(f"{partition} macro recall: **{macro['recall']:.2%}**", text)
            table = panel.dataframe[0].value
            self.assertEqual(table['Category'].tolist(), CLASS_CODES)
            np.testing.assert_allclose(table['F1'], [expected['per_class'][code]['f1-score'] for code in CLASS_CODES])
            chart = next(call.args[0] for call in chart_calls.call_args_list
                         if call.args[0].title == f'{partition} confusion matrix')
            data = chart.data
            actual = data.pivot(index='Actual', columns='Predicted', values='Count').loc[CLASS_CODES, CLASS_CODES]
            np.testing.assert_array_equal(actual.to_numpy(), expected['confusion_matrix'])
            row_totals = np.array(expected['confusion_matrix']).sum(axis=1)
            for index, code in enumerate(CLASS_CODES):
                self.assertAlmostEqual(data.loc[data['Actual'] == code, 'Row fraction'].sum(),
                                       1.0 if row_totals[index] else 0.0)

    def test_optional_malformed_benchmark_details_do_not_break_classification_workspace(self):
        detail = {'accuracy': .981, 'macro_f1': .9123,
                  'per_class': {'macro avg': {'precision': None, 'recall': 'invalid'}},
                  'confusion_matrix': 'invalid'}
        with patch.object(Path, 'read_text', self.benchmark_files(detail)):
            app = self.start_app()
        panel = next(block for block in [*app.expander, *app.status]
                     if block.label == 'Active model benchmark (test)')
        self.assertFalse(panel.dataframe)
        self.assertIn('Test accuracy: **98.10%**', '\n'.join(element.value for element in panel.markdown))

    def test_changing_input_route_clears_the_previous_result(self):
        app = self.start_app()
        app.get_by_key('heartbeat_source').set_value('Try a sample').run(timeout=30)
        app.button(key='classify').click().run(timeout=30)
        self.assertTrue(app.metric)
        app.get_by_key('heartbeat_source').set_value('Upload my heartbeat').run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state['heartbeat_prediction'])
        self.assertFalse(app.metric)
        self.assertTrue(app.button(key='classify').disabled)
        self.assertTrue(any('Your heartbeat will appear here' in element.value for element in app.info))

    def test_mismatched_validation_report_does_not_show_stale_scores(self):
        app = self.start_app()
        original_read_text = Path.read_text
        manifest_path = APP_MODEL_PATH.parent / 'manifest.json'

        def mismatched_manifest(path, *args, **kwargs):
            contents = original_read_text(path, *args, **kwargs)
            if path == manifest_path:
                manifest = json.loads(contents)
                manifest['best_epoch'] += 1
                return json.dumps(manifest)
            return contents

        with patch.object(Path, 'read_text', mismatched_manifest):
            app.run(timeout=30)
        self.assertFalse(app.exception)
        evaluation = next(block for block in [*app.expander, *app.status]
                          if block.label == 'Active model evaluation (validation)')
        self.assertTrue(any('Matching validation results are unavailable' in caption.value
                            for caption in evaluation.caption))
        self.assertFalse(evaluation.dataframe)
        self.assertFalse(evaluation.markdown)

    def test_upload_without_label_and_conflicting_label_have_same_prediction(self):
        app = self.upload(self.start_app(), self.beats[:1])
        self.assertFalse(app.button(key='classify').disabled)
        self.assertFalse(app.selectbox)
        app.button(key='classify').click().run(timeout=30)
        self.assertFalse(app.exception)
        expected_code = CLASS_CODES[int(self.expected[0].argmax())]
        self.assertIn(f'{expected_code} —', app.success[0].value)
        probabilities = app.session_state['heartbeat_prediction']['probabilities'].copy()
        np.testing.assert_allclose(probabilities, self.expected[:1], atol=1e-6)
        conflicting_label = (int(self.expected[0].argmax()) + 1) % 5
        self.upload(app, np.column_stack([self.beats[:1], [conflicting_label]]))
        app.button(key='classify').click().run(timeout=30)
        self.assertFalse(app.exception)
        np.testing.assert_allclose(app.session_state['heartbeat_prediction']['probabilities'], probabilities)

    def test_invalid_or_removed_upload_clears_previous_prediction(self):
        app = self.upload(self.start_app(), self.beats[:1])
        app.button(key='classify').click().run(timeout=30)
        self.assertTrue(app.success)
        app.file_uploader[0].set_value(('invalid.csv', b'1,2,3\n', 'text/csv')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertTrue(app.button(key='classify').disabled)
        self.assertFalse(app.success)
        app.file_uploader[0].set_value(None).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key='classify').disabled)
        self.assertFalse(app.metric)

    def test_previous_cnn_prediction_is_cleared_when_the_active_model_changes(self):
        app = self.upload(self.start_app(), self.beats[:1])
        # A previous app version stored only input and checkpoint mtime in its key.
        old_key = ('Upload my heartbeat' + hashlib.sha256(self.beats[:1].tobytes()).hexdigest()
                   + str(APP_MODEL_PATH.stat().st_mtime_ns))
        app.session_state['heartbeat_prediction'] = {'key': old_key, 'probabilities': np.ones((1, 5)) / 5}
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state['heartbeat_prediction'])
        self.assertFalse(app.metric)
        app.button(key='classify').click().run(timeout=30)
        self.assertFalse(app.exception)
        saved = app.session_state['heartbeat_prediction']
        self.assertIn(str(APP_MODEL_PATH.resolve()), saved['key'])
        self.assertEqual(saved['model_architecture'], self.architecture)
        np.testing.assert_allclose(saved['probabilities'], self.expected[:1], atol=1e-6)

    def test_missing_resnet_disables_prediction_and_clears_previous_result(self):
        app = self.upload(self.start_app(), self.beats[:1])
        app.button(key='classify').click().run(timeout=30)
        self.assertTrue(app.metric)
        original_is_file = Path.is_file

        def checkpoint_is_missing(path):
            return False if path == APP_MODEL_PATH else original_is_file(path)

        with patch.object(Path, 'is_file', checkpoint_is_missing):
            app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key='classify').disabled)
        self.assertIsNone(app.session_state['heartbeat_prediction'])
        self.assertFalse(app.metric)
        self.assertTrue(any('trained ResNet is unavailable' in warning.value for warning in app.warning))
        self.assertFalse(any('Active model:' in caption.value for caption in app.caption))

    def test_batch_upload_returns_one_category_per_heartbeat(self):
        app = self.upload(self.start_app(), self.beats)
        app.button(key='classify').click().run(timeout=30)
        self.assertFalse(app.exception)
        table = next(frame.value for frame in app.dataframe if 'predicted_class' in frame.value.columns)
        self.assertEqual(len(table), 2)
        self.assertEqual(table['predicted_class'].tolist(), [CLASS_CODES[int(k)] for k in self.expected.argmax(1)])
        np.testing.assert_allclose(table[[f'score_{code}' for code in CLASS_CODES]], self.expected, atol=1e-6)
        self.assertEqual(table['model_architecture'].tolist(), [self.architecture] * 2)
        self.assertEqual(table['model_checkpoint'].tolist(), [str(APP_MODEL_PATH.relative_to(ROOT))] * 2)
        app.number_input(key='preview_row').set_value(2).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(app.success)

    def test_55_percent_is_flagged_for_review_and_export_preserves_scores(self):
        scores = np.array([[.55,.40,.02,.02,.01],[.98,.01,.005,.003,.002]])
        with patch('ecg_pipeline.predict_cnn', return_value=scores):
            app = self.upload(self.start_app(),self.beats)
            app.button(key='classify').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any('Uncertain prediction' in w.value for w in app.warning))
        self.assertFalse(app.success)
        self.assertEqual(app.metric[0].value,'55.0%')
        table = next(frame.value for frame in app.dataframe if 'predicted_class' in frame.value.columns)
        self.assertEqual(table['review_required'].tolist(),[True,False])
        np.testing.assert_allclose(table[[f'score_{c}' for c in CLASS_CODES]],scores)


if __name__ == '__main__':
    unittest.main()
