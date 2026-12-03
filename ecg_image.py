"""Experimental ECG digitization with automatic alignment and trace selection.

Usable traces are selected geometrically and checked for timing; lead identity is unknown.
Perspective distortion and clinical interpretation remain outside this prototype.
"""
from dataclasses import dataclass
from fractions import Fraction
import io
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from scipy import ndimage
from scipy.signal import find_peaks, resample_poly

from ecg_pipeline import LENGTH

SAMPLE_RATE = 125
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


class ECGImageError(ValueError):
    """An image cannot be safely represented by this limited digitizer."""


@dataclass
class ExtractedTrace:
    x: np.ndarray  # Pixel coordinates in the original cropped image.
    y: np.ndarray
    normalized: np.ndarray
    overlay: Image.Image
    horizontal_coverage: float


@dataclass
class PaperBeats:
    signal: np.ndarray  # Digitized strip at 125 Hz, normalized across the strip.
    peaks: np.ndarray
    starts: np.ndarray  # Only peaks whose complete following window is visible.
    beats: np.ndarray
    window_samples: int
    rr_seconds: float


@dataclass
class ImageConversion:
    image: Image.Image
    bounds: tuple[int, int, int, int]
    rotation: float
    trace: ExtractedTrace
    beats: np.ndarray
    paper: PaperBeats | None
    input_format: str
    grid_pixels: float | None
    paper_speed: int | None
    notices: tuple[str, ...]


def read_ecg_image(contents: bytes) -> Image.Image:
    if not contents or len(contents) > MAX_IMAGE_BYTES:
        raise ECGImageError("Use a PNG or JPEG image smaller than 15 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents)) as original:
                if original.format not in {"PNG", "JPEG"}:
                    raise ECGImageError("Only PNG and JPEG images are supported.")
                if original.width * original.height > MAX_IMAGE_PIXELS:
                    raise ECGImageError("Image exceeds 20 megapixels. Crop or reduce its size first.")
                if min(original.size) < 32:
                    raise ECGImageError("Image is too small to extract a waveform.")
                image = ImageOps.exif_transpose(original)
                # Transparent screenshots are composited onto white, not black.
                rgba = image.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                result = Image.alpha_composite(white, rgba).convert("RGB")
                # Format tags describe the input contract, never a class label.
                for key in ("ECGInputFormat", "ECGPaperSpeed"):
                    if key in original.info:
                        result.info[key] = original.info[key]
                return result
    except ECGImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ECGImageError("This file could not be decoded as a usable PNG or JPEG.") from exc


def _ink_mask(rgb: np.ndarray, threshold: int, ink: str) -> np.ndarray:
    """Threshold ink and join horizontal raster gaps of at most two pixels.

    This bounded repair handles antialiasing/dropout, not missing ECG segments.
    Wide gaps and competing connected traces still fail the extraction checks.
    """
    if ink == "Blue":
        mask = ((rgb[:, :, 2] - rgb[:, :, 0] > 35)
                & (rgb[:, :, 2] - rgb[:, :, 1] > 10) & (rgb[:, :, 0] < threshold))
    else:
        mask = rgb.max(axis=2) < threshold
    return ndimage.binary_closing(mask, structure=np.ones((1, 3)))


def extract_trace(image: Image.Image, threshold: int = 150, ink: str = "Dark / black") -> ExtractedTrace:
    """Keep one connected trace; reject ambiguous grids, multiple leads, or gaps."""
    if ink not in {"Dark / black", "Blue"} or not 40 <= threshold <= 220:
        raise ECGImageError("Unsupported trace settings.")
    if image.width < 187 or image.height < 40:
        raise ECGImageError("Crop is too small. Keep at least 187 pixels of horizontal trace and 40 pixels of height.")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ECGImageError("Crop exceeds the image size limit.")
    original = image.convert("RGB")
    working = original.copy()
    working.thumbnail((2000, 1200), Image.Resampling.LANCZOS)
    rgb = np.asarray(working, dtype=np.int16)
    if np.median(rgb.max(axis=2)) < 150:
        raise ECGImageError("Use a clear ECG trace on a light background.")
    # Red/pink grid lines retain a bright red channel and are excluded.
    mask = _ink_mask(rgb, threshold, ink)
    if mask.mean() > 0.2:
        raise ECGImageError("Too much dark content. Crop one lead and exclude labels, borders, and shadows.")
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    regions = ndimage.find_objects(labels)
    counts = np.bincount(labels.ravel())
    candidates = []
    for number, region in enumerate(regions, start=1):
        if region is not None and counts[number] >= 15:
            width = region[1].stop - region[1].start
            candidates.append((width, int(counts[number]), number, region))
    if not candidates:
        raise ECGImageError("No continuous ECG trace was found. Check the crop, ink color, and darkness threshold.")
    candidates.sort(reverse=True, key=lambda item: (item[0], item[1]))
    width, _, number, region = candidates[0]
    if width < 0.75 * working.width:
        raise ECGImageError("The trace is fragmented or covers too little of the crop. Use a clearer image or a tighter crop.")
    if any(item[0] >= 0.5 * width for item in candidates[1:]):
        raise ECGImageError("More than one long trace or grid line was found. Crop a single lead and remove axes or dark grid lines.")
    selected = labels == number
    top, bottom = region[0].start, region[0].stop
    if top <= 1 or bottom >= working.height - 1:
        raise ECGImageError("The waveform touches the top or bottom of the crop. Include extra space so peaks are not cut off.")
    left, right = region[1].start, region[1].stop
    starts = selected & ~np.vstack([np.zeros((1, selected.shape[1]), dtype=bool), selected[:-1]])
    multiple = starts[:, left:right].sum(axis=0) > 1
    if multiple.mean() > 0.15:
        raise ECGImageError("Overlapping traces or grid artifacts make this crop ambiguous. Select a cleaner single lead.")
    xs = np.arange(left, right)
    ys = np.array([np.median(np.flatnonzero(selected[:, column])) for column in xs])
    if not np.isfinite(ys).all() or np.ptp(ys) < max(5, 0.03 * working.height):
        raise ECGImageError("The extracted line is flat or too small to resolve reliably.")
    x_scale = (original.width - 1) / (working.width - 1)
    y_scale = (original.height - 1) / (working.height - 1)
    xs, ys = xs * x_scale, ys * y_scale
    values = (ys.max() - ys) / np.ptp(ys)
    overlay = original.copy()
    ImageDraw.Draw(overlay).line(list(zip(xs.tolist(), ys.tolist())), fill=(0, 170, 210), width=2)
    return ExtractedTrace(xs, ys, values.astype(np.float32), overlay, width / working.width)


def prepared_plot_to_beat(trace: ExtractedTrace) -> np.ndarray:
    """For an image of an ALREADY prepared 187-sample window, including padding."""
    positions = np.linspace(trace.x[0], trace.x[-1], LENGTH)
    return np.interp(positions, trace.x, trace.normalized).astype(np.float32)[None, :]


def paper_strip_to_beats(trace: ExtractedTrace, large_box_pixels: float,
                         paper_speed: int = 25) -> PaperBeats:
    """Calibrate 5-mm paper boxes, sample at 125 Hz, and form R-peak-led windows.

    Uses 1.2 times median R-R as the window and right-pads to 187. Reference:
    https://arxiv.org/html/1805.00794 (preprocessing). Image min-max normalization
    and peak finding remain approximations; no real-photo accuracy is claimed.
    """
    if not np.isfinite(large_box_pixels) or not 5 <= large_box_pixels <= np.ptp(trace.x):
        raise ECGImageError("Mark a valid large 5-mm grid box inside the trace region.")
    if paper_speed not in {25, 50}:
        raise ECGImageError("Supported printed paper speeds are 25 or 50 mm/s.")
    pixels_per_second = large_box_pixels * paper_speed / 5
    duration = np.ptp(trace.x) / pixels_per_second
    if not 1.0 <= duration <= 10.5:
        raise ECGImageError("The calibrated crop must span 1–10 seconds and show at least three R peaks. Check the grid markers and paper speed.")
    source_rate = pixels_per_second / float(np.median(np.diff(trace.x)))
    if source_rate < SAMPLE_RATE:
        raise ECGImageError("The photo has too little horizontal detail for 125-Hz digitization at this scale. Use a higher-resolution crop.")
    ratio = Fraction(SAMPLE_RATE / source_rate).limit_denominator(10000)
    signal = resample_poly(-trace.y, ratio.numerator, ratio.denominator, padtype="line")
    count = int(np.floor(duration * SAMPLE_RATE)) + 1
    signal = signal[:count]
    if np.ptp(signal) < 1e-6:
        raise ECGImageError("The digitized waveform is flat.")
    signal = ((signal - signal.min()) / np.ptp(signal)).astype(np.float32)
    # Real strips have varying R amplitudes. A 90%-of-global-maximum cutoff
    # discarded otherwise clear beats; retain prominent peaks above 65%.
    # This remains an upright-peak heuristic, not a clinical QRS detector.
    peaks, _ = find_peaks(signal, height=0.65, prominence=0.25, distance=round(0.2 * SAMPLE_RATE))
    if len(peaks) < 3:
        raise ECGImageError("Fewer than three clear upright R peaks were detected. Include a longer single-lead strip or check the extraction. This prototype cannot segment this crop reliably.")
    rr = float(np.median(np.diff(peaks)))
    window = int(np.ceil(1.2 * rr))
    if window > LENGTH:
        raise ECGImageError("The detected heartbeat window exceeds the model's 187-sample limit. Check calibration; this strip may be unsupported.")
    starts = peaks[peaks + window <= len(signal)]
    if not len(starts):
        raise ECGImageError("No complete heartbeat window is visible. Include more of the strip.")
    beats = np.stack([np.pad(signal[start:start + window], (0, LENGTH - window)) for start in starts])
    return PaperBeats(signal, peaks, starts, beats, window, rr / SAMPLE_RATE)


def _red_grid(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    strength = rgb[:, :, 0] - (rgb[:, :, 1] + rgb[:, :, 2]) / 2
    return np.where((rgb[:, :, 0] > 100) & (strength > 12)
                    & (np.abs(rgb[:, :, 1] - rgb[:, :, 2]) < 60), strength, 0)


def _paper_region(image: Image.Image) -> tuple[int, int, int, int] | None:
    """Locate a connected, periodically gridded red/pink paper region.

    This removes browser chrome and surrounding text without OCR or labels.
    Grey paper continues through the full-image trace-selection path.
    """
    probe = image.copy()
    probe.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    mask = _red_grid(probe) > 0
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)))
    labels, _ = ndimage.label(mask)
    regions = ndimage.find_objects(labels)
    candidates = []
    for region in regions:
        if region is None:
            continue
        height = region[0].stop - region[0].start
        width = region[1].stop - region[1].start
        if width >= max(180, probe.width * .2) and height >= 40:
            candidates.append((width * height, region))
    for _, region in sorted(candidates, key=lambda item: item[0], reverse=True)[:5]:
        # Preserve a small margin so the outermost trace is not clipped.
        xscale, yscale = image.width / probe.width, image.height / probe.height
        bounds = (max(0, int((region[1].start - 4) * xscale)),
                  max(0, int((region[0].start - 4) * yscale)),
                  min(image.width, int((region[1].stop + 4) * xscale)),
                  min(image.height, int((region[0].stop + 4) * yscale)))
        crop = image.crop(bounds)
        try:
            detect_large_grid_box(crop)
        except ECGImageError:
            continue
        if crop.width * crop.height < image.width * image.height * .85:
            return bounds
        return None
    return None


def _deskew_angle(image: Image.Image) -> float:
    """Estimate a small tilt from straight grid lines, or the trace baseline."""
    small = image.copy()
    small.thumbnail((700, 700))
    grid = _red_grid(small)
    rgb = np.asarray(small, dtype=np.int16)
    blue = ((rgb[:, :, 2] - rgb[:, :, 0] > 35)
            & (rgb[:, :, 2] - rgb[:, :, 1] > 10) & (rgb[:, :, 0] < 150))
    mask = (grid > 0) if np.count_nonzero(grid) > 0.008 * grid.size else ((rgb.max(axis=2) < 150) | blue)
    if np.count_nonzero(mask) < 25:
        return 0.0

    def score(angle):
        rotated = ndimage.rotate(mask, angle, reshape=True, order=0, cval=0, prefilter=False)
        # Squared projections favor straight lines in either grid direction.
        rows = rotated.sum(axis=1).astype(float)
        cols = rotated.sum(axis=0).astype(float)
        return float(np.sum(rows ** 2) + np.sum(cols ** 2))

    coarse = np.arange(-15, 16, 1.0)
    best = float(max(coarse, key=score))
    fine = np.arange(best - 0.75, best + 0.76, 0.25)
    best = float(max(fine, key=score))
    return 0.0 if abs(best) < 0.25 else best


def _trace_regions(image: Image.Image, threshold: int, ink: str):
    rgb = np.asarray(image, dtype=np.int16)
    mask = _ink_mask(rgb, threshold, ink)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    regions = ndimage.find_objects(labels)
    counts = np.bincount(labels.ravel())
    candidates = []
    for number, region in enumerate(regions, start=1):
        if region is None:
            continue
        height = region[0].stop - region[0].start
        width = region[1].stop - region[1].start
        if width < max(160, image.width * 0.25) or height < 6 or width < 2.5 * height or counts[number] < 40:
            continue
        selected = labels[region] == number
        ys = np.array([np.median(np.flatnonzero(selected[:, x])) for x in range(width)])
        if not np.isfinite(ys).all() or np.ptp(ys) < 5:
            continue
        waveform = (ys.max() - ys) / np.ptp(ys)
        # Upright, sparse peaks distinguish 180-degree rotation for supported leads.
        # Negative-QRS and unusual morphologies may remain unsupported.
        polarity = float(np.mean((waveform - np.median(waveform)) ** 3))
        margin = max(14, round(height * 0.12))
        bounds = (max(0, region[1].start - 6), max(0, region[0].start - margin),
                  min(image.width, region[1].stop + 6), min(image.height, region[0].stop + margin))
        candidates.append((width, polarity, bounds))
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def detect_large_grid_box(image: Image.Image) -> float:
    """Verify red or grey boxes using five intervals between heavier lines.

    Uniform lines alone do not establish whether a square is 1 mm or 5 mm.
    Nonuniform spacing is rejected instead of silently correcting perspective.
    """
    red = _red_grid(image).mean(axis=0)
    if red.max(initial=0) >= 5:
        projection = red
        minimum_prominence = 3
    else:
        # A column median suppresses sparse waveform ink while retaining vertical
        # grey grid lines. Remove slow illumination variation, not individual lines.
        darkness = 255 - np.asarray(image.convert("L"), dtype=np.float32)
        projection = np.median(darkness, axis=0)
        projection -= ndimage.gaussian_filter1d(projection, max(8, image.width / 30))
        minimum_prominence = 1.5
        if np.ptp(projection) < 4:
            raise ECGImageError("A measurable paper grid could not be detected. Use a clearer image with the grid visible.")
    peaks, properties = find_peaks(projection, prominence=max(minimum_prominence, float(projection.max()) * 0.15), distance=3)
    if len(peaks) < 7:
        raise ECGImageError("Not enough grid lines were found to establish the time scale. Include a wider strip or set the large-box size in Advanced image settings.")
    gaps = np.diff(peaks)
    small = float(np.median(gaps))
    if small < 3 or np.mean(np.abs(gaps - small) <= max(2, small * 0.15)) < 0.85:
        raise ECGImageError("The grid spacing is inconsistent. Use a straight-on photo; perspective correction is not supported.")
    strengths = properties["prominences"]
    heavy = peaks[strengths > float(np.median(strengths)) * 1.25]
    expected = small * 5
    large_gaps = np.diff(heavy)
    verified = large_gaps[np.abs(large_gaps - expected) <= max(3, expected * 0.12)]
    if len(verified) < 1:
        raise ECGImageError("Large 5-mm boxes could not be distinguished from small squares. Set the large-box size in Advanced image settings.")
    return float(np.median(verified))


def convert_ecg_image(image: Image.Image, *, input_format="auto", paper_speed=None,
                      grid_pixels=None, threshold=150, ink="Auto", automatic=True) -> ImageConversion:
    """Align, select, calibrate, and digitize using pixels and format metadata only.

    No dataset, filename, class label, or classifier prediction influences the
    crop, orientation, or preprocessing decisions.
    """
    if input_format not in {"auto", "paper", "prepared"}:
        raise ECGImageError("Unsupported image input format.")
    if ink not in {"Auto", "Dark / black", "Blue"} or not 40 <= threshold <= 220:
        raise ECGImageError("Unsupported trace settings.")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ECGImageError("Image exceeds the image size limit.")
    if input_format == "auto":
        input_format = "prepared" if image.info.get("ECGInputFormat") == "prepared-heartbeat-187-v1" else "paper"
    notices = []
    if input_format == "paper":
        if paper_speed is None:
            tagged_speed = image.info.get("ECGPaperSpeed")
            if str(tagged_speed) in {"25", "50"}:
                paper_speed = int(tagged_speed)
            else:
                paper_speed = 25
                notices.append("Paper speed assumed: 25 mm/s. If the printout says 50 mm/s, change it in Advanced image settings.")
        if paper_speed not in {25, 50}:
            raise ECGImageError("Supported printed paper speeds are 25 or 50 mm/s.")

    original = image.convert("RGB")
    if automatic and input_format == "paper":
        region = _paper_region(original)
        if region is not None:
            original = original.crop(region)
            notices.append("ECG paper region located automatically; surrounding page content was excluded.")
    # Limit processing cost while retaining the input's geometry and scale.
    source_width = original.width
    original.thumbnail((2400, 1800), Image.Resampling.LANCZOS)
    scale = original.width / source_width
    if grid_pixels is not None:
        grid_pixels = float(grid_pixels) * scale
    if automatic:
        angle = _deskew_angle(original)
        aligned = original.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white") if angle else original
        result = None
        last_error = None
        # Keep shorter candidates: a long connected region can contain several
        # overlapping leads. Selection never uses classifier scores or labels.
        for candidate_threshold in dict.fromkeys((threshold, 110, 80, 190)):
            orientations = []
            for turn in (0, 90, 180, 270):
                candidate_image = aligned.rotate(turn, expand=True) if turn else aligned
                for candidate_ink in (("Dark / black", "Blue") if ink == "Auto" else (ink,)):
                    regions = _trace_regions(candidate_image, candidate_threshold, candidate_ink)
                    for width, polarity, candidate_bounds in regions[:16]:
                        orientations.append((width, polarity, turn, candidate_image,
                                             candidate_ink, candidate_bounds, len(regions)))
            if not orientations:
                continue
            longest = max(item[0] for item in orientations)
            # Similar lengths are ranked by upright peak geometry; progressively
            # shorter traces remain available if extraction or timing fails.
            orientations.sort(key=lambda item: (int((longest - item[0]) / max(1, longest * .02)),
                                                 -item[1]))
            for _, _, turn, candidate_image, candidate_ink, candidate_bounds, count in orientations:
                try:
                    crop = candidate_image.crop(candidate_bounds)
                    trace = extract_trace(crop, threshold=candidate_threshold, ink=candidate_ink)
                    candidate_grid = grid_pixels
                    paper = None
                    if input_format == "prepared":
                        beats = prepared_plot_to_beat(trace)
                    else:
                        if candidate_grid is None:
                            try:
                                candidate_grid = detect_large_grid_box(crop)
                            except ECGImageError:
                                # A tall page can expose the grid more clearly
                                # than a tight crop dominated by waveform ink.
                                candidate_grid = detect_large_grid_box(candidate_image)
                        paper = paper_strip_to_beats(trace, candidate_grid, paper_speed)
                        beats = paper.beats
                    result = (trace, angle + turn, candidate_image, candidate_bounds,
                              count, candidate_grid, paper, beats)
                    break
                except ECGImageError as exc:
                    last_error = exc
            if result is not None:
                if candidate_threshold != threshold:
                    notices.append("Trace contrast adjusted automatically to separate waveform ink from the grid.")
                break
        if result is None:
            detail = f" {last_error}" if last_error else ""
            raise ECGImageError("Automatic extraction could not recover a clear, calibrated heartbeat trace." + detail)
        trace, rotation, aligned, bounds, count, grid_pixels, paper, beats = result
        if count > 1:
            notices.append("Several traces were found. A clear trace that passed extraction and timing checks was selected automatically; its lead identity is unverified.")
    else:
        aligned = original
        bounds = (0, 0, aligned.width, aligned.height)
        rotation = 0.0
        if ink == "Auto":
            try:
                trace = extract_trace(aligned, threshold=threshold)
            except ECGImageError:
                trace = extract_trace(aligned, threshold=threshold, ink="Blue")
        else:
            trace = extract_trace(aligned, threshold=threshold, ink=ink)

    if not automatic:
        paper = None
        if input_format == "prepared":
            beats = prepared_plot_to_beat(trace)
            grid_pixels = None
            paper_speed = None
        else:
            if grid_pixels is None:
                grid_pixels = detect_large_grid_box(aligned.crop(bounds))
            paper = paper_strip_to_beats(trace, grid_pixels, paper_speed)
            beats = paper.beats
    if input_format == "prepared":
        grid_pixels = None
        paper_speed = None
    return ImageConversion(aligned, bounds, rotation, trace, beats, paper, input_format,
                           grid_pixels, paper_speed, tuple(notices))
