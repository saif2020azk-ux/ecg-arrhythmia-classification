"""Known-waveform reconstruction tests; these do not validate patient photos."""
import io
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from PIL.PngImagePlugin import PngInfo

from ecg_image import (ECGImageError, convert_ecg_image, detect_large_grid_box, extract_trace, paper_strip_to_beats,
                       prepared_plot_to_beat, read_ecg_image)


def draw_waveform(values, width=1200, height=320, ink="black", grid=True):
    image = Image.new('RGB', (width, height), 'white')
    drawing = ImageDraw.Draw(image)
    if grid:
        for x in range(0, width, 20):
            drawing.line((x, 0, x, height), fill=(230, 150, 150) if x % 100 == 0 else (255, 215, 215))
        for y in range(0, height, 20):
            drawing.line((0, y, width, y), fill=(230, 150, 150) if y % 100 == 0 else (255, 215, 215))
    xs = np.linspace(16, width - 17, len(values))
    ys = 20 + (1 - np.asarray(values)) * (height - 41)
    drawing.line(list(zip(xs, ys)), fill=ink, width=3)
    return image


def paper_fixture():
    # 2001 trace pixels at 500 px/s; one large box is exactly 100 pixels.
    t = np.arange(2001) / 500
    signal = np.full_like(t, 0.18)
    for peak in np.arange(0.4, 4, 0.8):
        signal += 0.75 * np.exp(-0.5 * ((t - peak) / 0.014) ** 2)
        signal += 0.16 * np.exp(-0.5 * ((t - peak - 0.22) / 0.055) ** 2)
    image = draw_waveform(signal, width=2033)
    return image, signal


def overlapping_page_fixture():
    strip, _ = paper_fixture()
    page = Image.new('RGB', (2400, 1000), 'white')
    draw = ImageDraw.Draw(page)
    xs = np.arange(40, 2350)
    for sign in (-1, 1):
        draw.line([(int(x), int(180 + sign * 70 * np.sin(x / 60))) for x in xs],
                  fill='black', width=3)
    page.paste(strip, (70, 550))
    return page.convert('L').convert('RGB')


def browser_screenshot_fixture():
    strip, _ = paper_fixture()
    page = Image.new('RGB', (3000, 2000), '#f4f4f4')
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, 2999, 180), fill='#202124')
    draw.rectangle((0, 181, 2999, 300), fill='#00bfa5')
    draw.rectangle((2350, 480, 2890, 1850), fill='#ffe923')
    draw.text((250, 450), 'Example page title and diagnosis text', fill='black')
    draw.text((2400, 600), 'ADVERTISEMENT', fill='black')
    page.paste(strip, (250, 750))
    return page


class ECGImageTests(unittest.TestCase):
    def test_reconstruct_prepared_waveform_on_red_grid(self):
        t = np.linspace(0, 1, 187)
        beat = 0.1 + 0.9 * np.exp(-((t - 0.2) / 0.025) ** 2) + 0.15 * np.exp(-((t - 0.45) / 0.08) ** 2)
        beat[140:] = 0
        beat /= beat.max()
        result = prepared_plot_to_beat(extract_trace(draw_waveform(beat)))
        self.assertEqual(result.shape, (1, 187))
        self.assertLess(float(np.sqrt(np.mean((result[0] - beat) ** 2))), 0.025)

    def test_blue_trace_on_white_background(self):
        beat = (np.sin(np.linspace(0, 2 * np.pi, 187)) + 1) / 2
        image = draw_waveform(beat, ink=(10, 80, 200), grid=False)
        result = prepared_plot_to_beat(extract_trace(image, ink='Blue'))
        self.assertLess(float(np.sqrt(np.mean((result[0] - beat) ** 2))), 0.02)

    def test_only_tiny_raster_gaps_are_repaired(self):
        values = (np.sin(np.linspace(0, 2 * np.pi, 187)) + 1) / 2
        image = draw_waveform(values, grid=False)
        repaired = image.copy()
        ImageDraw.Draw(repaired).rectangle((500, 0, 501, image.height), fill='white')
        trace = extract_trace(repaired)
        self.assertGreater(trace.horizontal_coverage, 0.95)
        missing = image.copy()
        ImageDraw.Draw(missing).rectangle((490, 0, 510, image.height), fill='white')
        with self.assertRaises(ECGImageError):
            extract_trace(missing)

    def test_paper_grid_recovers_timing_and_pads_complete_windows(self):
        image, _ = paper_fixture()
        result = paper_strip_to_beats(extract_trace(image), 100, 25)
        self.assertAlmostEqual(result.rr_seconds, 0.8, delta=0.016)
        np.testing.assert_allclose(result.peaks / 125, np.arange(0.4, 4, 0.8), atol=0.016)
        self.assertEqual(result.beats.shape[1], 187)
        self.assertTrue(np.all(result.beats[:, result.window_samples:] == 0))
        self.assertTrue(np.all(result.starts + result.window_samples <= len(result.signal)))
        self.assertTrue(np.isfinite(result.beats).all())
        self.assertGreaterEqual(result.beats.min(), 0)
        self.assertLessEqual(result.beats.max(), 1)

    def test_paper_strip_retains_variable_r_amplitudes_without_weak_t_peaks(self):
        t = np.arange(2001) / 500
        signal = np.full_like(t, 0.1)
        for peak, amplitude in zip(np.arange(0.4, 4, 0.8), (0.9, 0.68, 0.8, 0.72, 0.86)):
            signal += amplitude * np.exp(-0.5 * ((t - peak) / 0.014) ** 2)
            signal += 0.25 * np.exp(-0.5 * ((t - peak - 0.24) / 0.055) ** 2)
        result = paper_strip_to_beats(extract_trace(draw_waveform(signal, width=2033)), 100, 25)
        np.testing.assert_allclose(result.peaks / 125, np.arange(0.4, 4, 0.8), atol=0.016)
        self.assertAlmostEqual(result.rr_seconds, 0.8, delta=0.016)
        self.assertEqual(result.beats.shape, (4, 187))

    def test_reject_blank_flat_multiple_and_clipped_traces(self):
        blank = Image.new('RGB', (1000, 300), 'white')
        flat = blank.copy()
        ImageDraw.Draw(flat).line((0, 150, 999, 150), fill='black', width=3)
        multiple = blank.copy()
        draw = ImageDraw.Draw(multiple)
        for offset in [70, 210]:
            draw.line([(x, offset + 20 * np.sin(x / 80)) for x in range(1000)], fill='black', width=3)
        clipped = draw_waveform((np.sin(np.linspace(0, 7, 187)) + 1) / 2).crop((0, 80, 1200, 250))
        for name, image in [('blank', blank), ('flat', flat), ('multiple', multiple), ('clipped', clipped)]:
            with self.subTest(name=name), self.assertRaises(ECGImageError):
                extract_trace(image)

    def test_reject_invalid_calibration_and_missing_peaks(self):
        image, _ = paper_fixture()
        trace = extract_trace(image)
        for box, speed in [(0, 25), (float('nan'), 25), (100, 100), (3000, 25)]:
            with self.subTest(box=box, speed=speed), self.assertRaises(ECGImageError):
                paper_strip_to_beats(trace, box, speed)
        single = draw_waveform((np.sin(np.linspace(0, 2 * np.pi, 187)) + 1) / 2)
        with self.assertRaisesRegex(ECGImageError, 'three'):
            paper_strip_to_beats(extract_trace(single), 100, 25)

    def test_decode_actual_png_and_reject_other_files(self):
        image, _ = paper_fixture()
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        decoded = read_ecg_image(buffer.getvalue())
        self.assertEqual(decoded.mode, 'RGB')
        self.assertEqual(decoded.size, image.size)
        with self.assertRaises(ECGImageError):
            read_ecg_image(b'not an image')
        with self.assertRaises(ECGImageError):
            read_ecg_image(b'x' * (15 * 1024 * 1024 + 1))

    def test_automatic_rotation_crop_and_paper_calibration(self):
        image, _ = paper_fixture()
        image = ImageOps.expand(image, border=(75, 95, 40, 60), fill='white')
        for angle in (0, 90, 180, 270, 7, -6):
            with self.subTest(angle=angle):
                result = convert_ecg_image(image.rotate(angle, expand=True, fillcolor='white'))
                self.assertEqual(result.input_format, 'paper')
                self.assertAlmostEqual(result.paper.rr_seconds, 0.8, delta=0.025)
                self.assertEqual(result.beats.shape, (4, 187))
                self.assertTrue(np.isfinite(result.beats).all())
                self.assertTrue(any('Paper speed assumed' in n for n in result.notices))

    def test_prepared_plot_rotation_preserves_known_waveform(self):
        t = np.linspace(0, 1, 187)
        beat = 0.1 + 0.9 * np.exp(-((t - 0.2) / 0.025) ** 2) + 0.15 * np.exp(-((t - 0.45) / 0.08) ** 2)
        beat[140:] = 0
        beat /= beat.max()
        for angle in (0, 90, 180, 270, 7):
            with self.subTest(angle=angle):
                image = draw_waveform(beat).rotate(angle, expand=True, fillcolor='white')
                result = convert_ecg_image(image, input_format='prepared')
                self.assertLess(float(np.sqrt(np.mean((result.beats[0] - beat) ** 2))), 0.04)

    def test_format_metadata_is_preserved_without_class_information(self):
        image = draw_waveform((np.sin(np.linspace(0, 2 * np.pi, 187)) + 1) / 2)
        metadata = PngInfo()
        metadata.add_text('ECGInputFormat', 'prepared-heartbeat-187-v1')
        metadata.add_text('dataset_label', 'V')
        output = io.BytesIO()
        image.save(output, format='PNG', pnginfo=metadata)
        decoded = read_ecg_image(output.getvalue())
        self.assertNotIn('dataset_label', decoded.info)
        result = convert_ecg_image(decoded)
        self.assertEqual(result.input_format, 'prepared')
        self.assertIsNone(result.paper)
        self.assertEqual(result.beats.shape, (1, 187))

    def test_auto_detects_blue_ink_and_straightens_without_a_grid(self):
        t = np.linspace(0, 1, 187)
        beat = .1 + .9 * np.exp(-((t - .2) / .025) ** 2)
        beat[140:] = 0
        image = draw_waveform(beat, ink=(10, 80, 200), grid=False)
        image = image.rotate(97, expand=True, fillcolor='white')
        result = convert_ecg_image(image, input_format='prepared')
        self.assertLess(float(np.sqrt(np.mean((result.beats[0] - beat) ** 2))), .04)

    def test_auto_selects_longest_trace_from_separate_rows(self):
        strip, _ = paper_fixture()
        image = Image.new('RGB', (2200, 950), 'white')
        short = draw_waveform((np.sin(np.linspace(0, 6, 187)) + 1) / 2)
        image.paste(short, (100, 50))
        image.paste(strip, (50, 550))
        ImageDraw.Draw(image).text((100, 400), 'ECG example header', fill='black')
        result = convert_ecg_image(image, paper_speed=25)
        self.assertTrue(any('paper region located automatically' in n for n in result.notices))
        self.assertAlmostEqual(result.paper.rr_seconds, 0.8, delta=0.025)

    def test_browser_screenshot_automatically_excludes_chrome_and_advert(self):
        page = browser_screenshot_fixture()
        result = convert_ecg_image(page)
        self.assertLess(result.image.width, page.width)
        self.assertLess(result.image.height, 400)
        self.assertAlmostEqual(result.grid_pixels, 100, delta=2)
        self.assertAlmostEqual(result.paper.rr_seconds, .8, delta=.025)
        self.assertEqual(result.beats.shape, (4, 187))
        self.assertTrue(any('surrounding page content was excluded' in n for n in result.notices))

    def test_automatic_grid_does_not_guess_from_uniform_or_missing_grid(self):
        for uniform in (False, True):
            image = Image.new('RGB', (1200, 300), 'white')
            if uniform:
                drawing = ImageDraw.Draw(image)
                for x in range(10, 1200, 20):
                    drawing.line((x, 0, x, 299), fill=(255, 180, 180))
            with self.subTest(uniform=uniform), self.assertRaises(ECGImageError):
                detect_large_grid_box(image)

    def test_paper_speed_override_changes_timing_and_manual_grid_can_be_used(self):
        image, _ = paper_fixture()
        normal = convert_ecg_image(image, paper_speed=25)
        fast = convert_ecg_image(image, paper_speed=50, grid_pixels=100)
        self.assertAlmostEqual(fast.paper.rr_seconds, normal.paper.rr_seconds / 2, delta=0.02)
        self.assertFalse(any('Paper speed assumed' in n for n in fast.notices))

    def test_automatic_blank_and_flat_images_are_rejected(self):
        image = Image.new('RGB', (1200, 320), 'white')
        with self.assertRaises(ECGImageError):
            convert_ecg_image(image)
        ImageDraw.Draw(image).line((10, 150, 1180, 150), fill='black', width=3)
        with self.assertRaises(ECGImageError):
            convert_ecg_image(image)

    def test_grey_grid_jpeg_is_calibrated_automatically(self):
        image, _ = paper_fixture()
        image = image.convert('L').convert('RGB')
        content = io.BytesIO()
        image.save(content, format='JPEG', quality=90)
        result = convert_ecg_image(read_ecg_image(content.getvalue()))
        self.assertAlmostEqual(result.grid_pixels, 100, delta=2)
        self.assertAlmostEqual(result.paper.rr_seconds, .8, delta=.025)
        self.assertEqual(result.beats.shape, (4, 187))

    def test_shorter_clear_trace_survives_longer_overlapping_traces(self):
        # Two connected, crossing traces form a longer but ambiguous component.
        result = convert_ecg_image(overlapping_page_fixture())
        self.assertGreater(result.bounds[1], 500)
        self.assertAlmostEqual(result.paper.rr_seconds, .8, delta=.025)
        self.assertEqual(result.beats.shape, (4, 187))

    def test_dark_grey_grid_triggers_automatic_contrast_adjustment(self):
        image, _ = paper_fixture()
        pixels = np.asarray(image.convert('L')).copy()
        pixels[(pixels > 0) & (pixels < 200)] = 125
        image = Image.fromarray(pixels).convert('RGB')
        result = convert_ecg_image(image)
        self.assertAlmostEqual(result.paper.rr_seconds, .8, delta=.025)
        self.assertTrue(any('contrast adjusted automatically' in n for n in result.notices))

    def test_grey_uniform_grid_is_not_treated_as_known_five_mm_boxes(self):
        image = Image.new('RGB', (1200, 300), 'white')
        draw = ImageDraw.Draw(image)
        for x in range(10, 1200, 20):
            draw.line((x, 0, x, 299), fill=(190, 190, 190))
        with self.assertRaises(ECGImageError):
            detect_large_grid_box(image)


if __name__ == '__main__':
    unittest.main()
