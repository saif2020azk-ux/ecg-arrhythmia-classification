"""Exercise automatic image preparation and real model inference together."""
import io
import unittest

from streamlit.testing.v1 import AppTest
from PIL.PngImagePlugin import PngInfo
import numpy as np

from ecg_image import convert_ecg_image, read_ecg_image
from ecg_pipeline import APP_MODEL_PATH, ROOT, load_checkpoint, predict_cnn
from tests.test_ecg_image import (draw_waveform, paper_fixture, overlapping_page_fixture,
                                 browser_screenshot_fixture)


@unittest.skipUnless(APP_MODEL_PATH.is_file(), 'Requires the active trained ResNet.')
class ImageAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, checkpoint = load_checkpoint(APP_MODEL_PATH)
        assert checkpoint['architecture'] in {'resnet1d', 'se_resnet1d'}
        cls.architecture = checkpoint['architecture']

    def start_app(self):
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)
        self.assertEqual(app.get_by_key('heartbeat_source').value, 'Upload ECG image')
        self.assertFalse(app.exception)
        return app

    def test_photo_is_default_and_does_not_predict_without_input(self):
        app = self.start_app()
        self.assertEqual(app.file_uploader[0].key, 'ecg_image_file')
        self.assertTrue(app.button(key='classify').disabled)
        self.assertIsNone(app.session_state['heartbeat_prediction'])
        self.assertFalse(app.metric)
        self.assertTrue(any('converted and classified automatically' in element.value
                            for element in app.markdown))

    def test_upload_automatically_prepares_rotated_strip_and_classifies_all_beats(self):
        image, _ = paper_fixture()
        image = image.rotate(97, expand=True, fillcolor='white')
        content = io.BytesIO()
        image.save(content, format='PNG')
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('ecg.png', content.getvalue(), 'image/png')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertFalse(app.button(key='classify').disabled)
        self.assertTrue(any('Experimental image prediction' in warning.value for warning in app.warning))
        self.assertEqual(len(app.metric), 1)
        self.assertFalse(any(button.key == 'convert_image' for button in app.button))
        self.assertEqual(len(app.slider), 1)  # Only optional ink threshold; no rotation/crop sliders.
        self.assertEqual(len(app.session_state['heartbeat_prediction']['probabilities']), 4)
        self.assertEqual(len(app.session_state['image_conversion']['result'].beats), 4)
        self.assertTrue(any('Photo converted automatically: 4 heartbeats' in element.value
                            for element in app.success))
        saved = app.session_state['heartbeat_prediction']
        expected = predict_cnn(self.model, app.session_state['image_conversion']['result'].beats, 'cpu')
        np.testing.assert_allclose(saved['probabilities'], expected, atol=1e-6)
        self.assertEqual(saved['model_architecture'], self.architecture)
        self.assertEqual(saved['model_checkpoint'], str(APP_MODEL_PATH.relative_to(ROOT)))
        app.run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 1)
        app.number_input(key='preview_row').set_value(2).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 1)

    def test_bundled_prepared_image_uses_active_resnet_and_ignores_filename(self):
        contents = (ROOT / 'testing samples/teacher demo/example_03.png').read_bytes()
        converted = convert_ecg_image(read_ecg_image(contents))
        self.assertEqual(converted.input_format, 'prepared')
        expected = predict_cnn(self.model, converted.beats, 'cpu')
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('unrelated-name.png', contents, 'image/png')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        saved = app.session_state['heartbeat_prediction']
        np.testing.assert_allclose(saved['probabilities'], expected, atol=1e-6)
        self.assertEqual(saved['model_architecture'], self.architecture)
        self.assertIn(str(APP_MODEL_PATH.resolve()), saved['key'])
        self.assertEqual(len(app.metric), 1)

    def test_grey_multitrace_page_is_automatically_prepared_and_classified(self):
        content = io.BytesIO()
        overlapping_page_fixture().save(content, format='JPEG', quality=90)
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('page.jpg', content.getvalue(), 'image/jpeg')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        converted = app.session_state['image_conversion']['result']
        self.assertGreater(converted.bounds[1], 500)
        self.assertEqual(converted.beats.shape, (4, 187))
        self.assertEqual(converted.input_format, 'paper')
        self.assertFalse(app.checkbox[0].value)  # No manual crop or rotation.
        expected = predict_cnn(self.model, converted.beats, 'cpu')
        np.testing.assert_allclose(app.session_state['heartbeat_prediction']['probabilities'], expected, atol=1e-6)

    def test_browser_screenshot_is_automatically_cropped_and_classified(self):
        content = io.BytesIO()
        browser_screenshot_fixture().save(content, format='PNG')
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('screen.png', content.getvalue(), 'image/png')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        converted = app.session_state['image_conversion']['result']
        self.assertEqual(converted.beats.shape, (4, 187))
        self.assertLess(converted.image.height, 400)
        expected = predict_cnn(self.model, converted.beats, 'cpu')
        np.testing.assert_allclose(app.session_state['heartbeat_prediction']['probabilities'], expected, atol=1e-6)

    def test_external_paper_crops_follow_the_actual_image_path(self):
        sources = ROOT / 'testing samples/teacher demo/external_sources.json'
        if not sources.exists():
            self.skipTest('External source image fixtures are not installed.')
        import json
        for row in json.loads(sources.read_text())['examples']:
            with self.subTest(number=row['number']):
                contents = (sources.parent / f"example_{row['number']:02d}.png").read_bytes()
                decoded = read_ecg_image(contents)
                self.assertNotIn('ECGInputFormat', decoded.info)
                converted = convert_ecg_image(decoded)
                self.assertEqual(converted.input_format, 'paper')
                self.assertEqual(converted.beats.shape[1], 187)
                app = self.start_app()
                app.file_uploader(key='ecg_image_file').set_value(('unlabeled.png', contents, 'image/png')).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                expected = predict_cnn(self.model, converted.beats, 'cpu')
                np.testing.assert_allclose(app.session_state['heartbeat_prediction']['probabilities'], expected, atol=1e-6)
                self.assertEqual(len(app.session_state['image_conversion']['result'].beats), len(expected))

    def test_settings_recompute_and_replacing_or_removing_upload_clears_prediction(self):
        image, _ = paper_fixture()
        content = io.BytesIO()
        image.save(content, format='PNG')
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('ecg.png', content.getvalue(), 'image/png')).run(timeout=30)
        old_key = app.session_state['image_conversion']['key']
        app.selectbox(key='image_paper_speed').set_value(50).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertNotEqual(app.session_state['image_conversion']['key'], old_key)
        self.assertAlmostEqual(app.session_state['image_conversion']['result'].paper.rr_seconds, 0.4, delta=0.02)
        app.file_uploader(key='ecg_image_file').set_value(('bad.png', b'bad image', 'image/png')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertIsNone(app.session_state['heartbeat_prediction'])
        self.assertIsNone(app.session_state['image_conversion'])
        self.assertFalse(app.metric)
        app.file_uploader(key='ecg_image_file').set_value(None).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertTrue(app.button(key='classify').disabled)

    def test_prepared_plot_metadata_works_with_arbitrary_filename(self):
        t = np.linspace(0, 1, 187)
        beat = .1 + .9 * np.exp(-((t - .2) / .025) ** 2)
        beat[140:] = 0
        image = draw_waveform(beat)
        content = io.BytesIO()
        metadata = PngInfo()
        metadata.add_text('ECGInputFormat', 'prepared-heartbeat-187-v1')
        image.save(content, format='PNG', pnginfo=metadata)
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('arbitrary-name.png', content.getvalue(), 'image/png')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state['image_conversion']['result'].input_format, 'prepared')
        self.assertEqual(len(app.metric), 1)

    def test_missing_grid_can_be_corrected_with_prepared_format_override(self):
        beat = (.1 + .9 * np.exp(-((np.linspace(0, 1, 187) - .2) / .025) ** 2))
        content = io.BytesIO()
        draw_waveform(beat, grid=False).save(content, format='PNG')
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('plot.png', content.getvalue(), 'image/png')).run(timeout=30)
        self.assertTrue(app.error)
        self.assertFalse(app.metric)
        self.assertTrue(app.button(key='classify').disabled)
        app.selectbox(key='image_input_format').set_value('Prepared heartbeat plot (demo)').run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.metric), 1)

    def test_manual_adjustments_remain_optional_and_do_not_require_conversion_button(self):
        image, _ = paper_fixture()
        content = io.BytesIO()
        image.save(content, format='PNG')
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('ecg.png', content.getvalue(), 'image/png')).run(timeout=30)
        app.checkbox[0].check().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.slider), 4)
        self.assertEqual(len(app.metric), 1)
        self.assertAlmostEqual(app.session_state['image_conversion']['result'].rotation, 0)

    def test_invalid_image_never_enables_classification(self):
        app = self.start_app()
        app.file_uploader(key='ecg_image_file').set_value(('ecg.png', b'not an image', 'image/png')).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertTrue(app.button(key='classify').disabled)
        self.assertFalse(app.metric)


if __name__ == '__main__':
    unittest.main()
