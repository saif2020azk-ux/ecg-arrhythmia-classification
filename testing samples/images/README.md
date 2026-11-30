# Image import demonstrations

These images are generated illustrations, not photographs of patient ECG printouts.

## Try the paper-strip workflow

1. Choose **ECG image** in the input selector.
2. Upload `paper_strip_demo.png`. This is an artificial repeating waveform for testing extraction, with no clinical ground-truth category.
3. Alignment, trace selection, grid detection, conversion, and prediction run automatically. The image carries its 25-mm/s demonstration speed as metadata.
4. Inspect the selected trace, cyan extraction overlay, and per-heartbeat results.
5. Optional corrections are in **Advanced image settings**. These are experimental model outputs.

## Try an image of a prepared heartbeat

Upload `heartbeat_01.png` through `heartbeat_05.png` directly. A format tag identifies them as prepared 187-sample plots, including padding; it contains no class label. These render the matching held-out CSV samples. The grid is decorative in these plots. If metadata was removed by an editor, select **Prepared heartbeat plot (demo)** in **Advanced image settings**.

Real photos require separate evaluation. Passing these demonstrations does not validate clinical or arbitrary-image use.
