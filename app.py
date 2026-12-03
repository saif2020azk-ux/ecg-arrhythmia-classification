"""Educational ECG viewer backed by a locally trained residual ECG model."""


def _launch_streamlit_if_needed():
    """Let an editor's Python Run button start the normal Streamlit server."""
    import os
    import sys
    from pathlib import Path

    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        pass  # The editor may use Python outside the project's virtual environment.
    else:
        if get_script_run_ctx(suppress_warning=True) is not None:
            return  # Already running inside Streamlit (or its app test runner).

    app_path = Path(__file__).resolve()
    venv_python = app_path.parent / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(venv_python) if venv_python.is_file() else sys.executable
    print("Starting the ECG app. Your browser will open shortly. Press Ctrl+C in this terminal to stop.", flush=True)
    os.execv(python, [python, "-m", "streamlit", "run", str(app_path),
                     "--server.address=localhost", "--server.headless=false",
                     "--server.showEmailPrompt=false", "--browser.gatherUsageStats=false",
                     *sys.argv[1:]])


if __name__ == "__main__":
    _launch_streamlit_if_needed()



import hashlib
import io
import json

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

from ecg_pipeline import (APP_MODEL_PATH, CLASS_CODES, CLASS_NAMES, MODEL_DISPLAY_NAMES, ROOT, load_checkpoint,
                          parse_uploaded_csv, predict_cnn)
from ecg_image import ECGImageError, convert_ecg_image, read_ecg_image
from ecg_confidence import MINIMUM_MARGIN, REVIEW_THRESHOLD, review_flags

from ecg_ui import category_guide, category_score_chart, matching_benchmark, model_evidence, waveform_chart
from ecg_frontend import (WAVE_CSS, WAVE_HTML, WAVE_JS, apply_design, benchmark_strip,
                          brand_header, empty_waveform, sidebar)

# Register once in the script's runtime, including fresh AppTest runtimes.
waveform_view = st.components.v2.component("pulse_waveform", html=WAVE_HTML, css=WAVE_CSS, js=WAVE_JS)

st.set_page_config(page_title="Pulse Studio · ECG research", page_icon=":material/monitor_heart:", layout="wide")
apply_design()
brand_header()
st.title("ECG signal studio")
st.markdown("Upload an ECG strip photo to extract and classify heartbeats automatically, or import a prepared CSV signal.")
torch.set_num_threads(2)
st.session_state.setdefault("heartbeat_prediction", None)
st.session_state.setdefault("image_conversion", None)
st.session_state.setdefault("image_upload_id", None)


@st.cache_resource(max_entries=2)
def get_model(path, modified_ns):
    return load_checkpoint(path)


@st.cache_data(max_entries=2)
def examples(path, modified_ns):
    with np.load(path, allow_pickle=False) as archive:
        waveforms, labels = archive["X_test"], archive["y_test"]
        return np.stack([waveforms[np.flatnonzero(labels == k)[0]] for k in range(5)])


model_path = APP_MODEL_PATH
model = None
checkpoint = None
if model_path.is_file():
    try:
        model, checkpoint = get_model(model_path, model_path.stat().st_mtime_ns)
        if checkpoint.get("architecture") not in {"resnet1d", "se_resnet1d"}:
            raise ValueError("The configured app checkpoint must contain a supported residual architecture.")
    except (ValueError, KeyError, RuntimeError, OSError):
        model, checkpoint = None, None
model_exists = model is not None
model_name = MODEL_DISPLAY_NAMES.get(
    checkpoint["architecture"] if model_exists else model_path.stem, "ECG residual model")
sidebar(model_name, model_exists)
if model_exists:
    benchmark_strip(matching_benchmark(model_path, checkpoint))

archive_path = ROOT / "processed/mitbih.npz"
signals = None
sample_index = None
image_details = None
source_labels = {"Upload my heartbeat": ":material/upload_file: CSV signal",
                 "Upload ECG image": ":material/image: ECG image",
                 "Try a sample": ":material/play_circle: Demo samples"}
source = st.segmented_control("Heartbeat source", list(source_labels),
                              format_func=source_labels.get, default="Upload ECG image",
                              required=True, key="heartbeat_source")
left, right = st.columns([1, 1.6], gap="medium")
input_panel = left.container(border=True, key="input_panel")
analysis_panel = right.container(border=True, key="analysis_panel")
with input_panel:
    st.subheader("Import an ECG photo" if source == "Upload ECG image" else "Import a heartbeat",
                 icon=":material/upload:")
    st.caption("The model is already trained. No category label is needed.")
    if source == "Upload my heartbeat":
        uploaded = st.file_uploader("Upload heartbeat CSV", type=["csv"], max_upload_size=50, key="heartbeat_csv")
        st.caption("One row of 187 normalized ECG sample values, between 0 and 1. No category label is required.")
        with st.expander("CSV format and a sample file"):
            st.write("Each row represents one already-segmented heartbeat. Use 187 numeric columns without a header. Multiple rows can be classified together.")
            st.write("A time,amplitude CSV with a header and exactly 187 uniformly spaced samples is also accepted. For a PNG or JPEG, choose Upload ECG image instead.")
            st.caption("If a dataset row includes a final class label, that label is ignored by the prediction model.")
            if archive_path.exists():
                sample = examples(archive_path, archive_path.stat().st_mtime_ns)[0]
                st.download_button("Download a sample heartbeat CSV",
                                   pd.DataFrame([sample]).to_csv(index=False, header=False),
                                   "sample_heartbeat.csv", "text/csv", key="sample_csv")
                st.caption("Download this file, then upload it above to try the full workflow.")
        if uploaded is not None:
            if uploaded.size > 50 * 1024 * 1024:
                st.error("Upload a CSV smaller than 50 MB.")
            else:
                try:
                    signals = parse_uploaded_csv(io.BytesIO(uploaded.getvalue()))
                except (ValueError, TypeError, pd.errors.ParserError, UnicodeDecodeError):
                    st.error("This CSV could not be read as a prepared heartbeat. Use 187 finite sample values in [0, 1] per row, with a changing waveform. For time/amplitude files, time must increase at equal intervals.")
    elif source == "Upload ECG image":
        st.warning("Experimental image conversion. It has not been validated on patient photos; the CSV accuracy figures do not apply to images.")
        st.write("Upload a clear ECG image. The app will straighten it, select a trace, extract heartbeats, and classify them automatically.")
        st.caption("Photo → extracted waveform → 187 samples per heartbeat → model predictions. No CSV conversion or classify click is needed.")
        image_file = st.file_uploader("Upload ECG photo or screenshot", type=["png", "jpg", "jpeg"],
                                      max_upload_size=15, key="ecg_image_file")
        if image_file is not None:
            try:
                contents = image_file.getvalue()
                file_key = hashlib.sha256(contents).hexdigest()[:16]
                if st.session_state["image_upload_id"] != file_key:
                    st.session_state["image_upload_id"] = file_key
                    st.session_state["image_conversion"] = None
                    st.session_state["heartbeat_prediction"] = None
                photo = read_ecg_image(contents)
                tagged_format = photo.info.get("ECGInputFormat")
                tagged_speed = photo.info.get("ECGPaperSpeed")
                bounds = None
                rotation = 0
                tilt = 0.0
                with st.expander("Advanced image settings"):
                    image_type = st.selectbox("Input format", ["Auto detect", "Printed ECG strip / photo", "Prepared heartbeat plot (demo)"],
                                              key="image_input_format")
                    st.caption("Bundled demo plots are recognized automatically. For other plots of an already-prepared 187-sample beat, choose the prepared-plot format explicitly.")
                    paper_speed = st.selectbox("Paper speed", [None, 25, 50],
                                               format_func=lambda value: "Automatic (25 mm/s if unspecified)" if value is None else f"{value} mm/s",
                                               key="image_paper_speed")
                    grid_override = st.number_input("Large 5-mm box width in pixels (0 = detect automatically)",
                                                    min_value=0.0, max_value=float(photo.width), value=0.0,
                                                    key=f"image_grid_override_{file_key}")
                    ink = st.selectbox("Trace ink", ["Auto", "Dark / black", "Blue"], key="image_ink")
                    threshold = st.slider("Ink threshold (increase for fainter traces)", 40, 220, 150, key="image_threshold")
                    manual = st.checkbox("Adjust crop and rotation manually", key=f"image_manual_{file_key}")
                    if manual:
                        rotation = st.selectbox("Rotate counterclockwise", [0, 90, 180, 270], key=f"image_rotation_{file_key}")
                        tilt = st.slider("Straighten (degrees)", -15.0, 15.0, 0.0, 0.5, key=f"image_tilt_{file_key}")
                        if rotation or tilt:
                            photo = photo.rotate(rotation + tilt, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
                        crop_key = f"{file_key}_{rotation}_{tilt}"
                        horizontal = st.slider("Crop: left and right edges", 0, photo.width, (0, photo.width), key=f"image_x_{crop_key}")
                        vertical = st.slider("Crop: top and bottom edges", 0, photo.height, (0, photo.height), key=f"image_y_{crop_key}")
                        bounds = (horizontal[0], vertical[0], horizontal[1], vertical[1])
                        if horizontal[1] - horizontal[0] < 187 or vertical[1] - vertical[0] < 40:
                            raise ECGImageError("Select a region at least 187 pixels wide and 40 pixels high.")
                        photo = photo.crop(bounds)
                input_format = {"Auto detect": "auto", "Printed ECG strip / photo": "paper",
                                "Prepared heartbeat plot (demo)": "prepared"}[image_type]
                if input_format == "auto" and tagged_format == "prepared-heartbeat-187-v1":
                    input_format = "prepared"
                if paper_speed is None and str(tagged_speed) in {"25", "50"}:
                    paper_speed = int(tagged_speed)
                settings = {"version": 4, "file": file_key, "format": input_format,
                            "manual": manual, "rotation": rotation + tilt, "bounds": bounds,
                            "grid": grid_override, "paper_speed": paper_speed, "ink": ink, "threshold": threshold}
                conversion_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
                converted = st.session_state["image_conversion"]
                if converted is None or converted["key"] != conversion_key:
                    st.session_state["heartbeat_prediction"] = None
                    with st.spinner("Straightening the image and extracting heartbeats…"):
                        try:
                            result = convert_ecg_image(photo, input_format=input_format, paper_speed=paper_speed,
                                                       grid_pixels=grid_override or None, ink=ink, threshold=threshold,
                                                       automatic=not manual)
                            converted = {"key": conversion_key, "result": result}
                        except ECGImageError as error:
                            converted = {"key": conversion_key, "error": str(error)}
                    st.session_state["image_conversion"] = converted
                if "error" in converted:
                    raise ECGImageError(converted["error"])
                result = converted["result"]
                signals = result.beats
                st.success(f"Photo converted automatically: {len(signals)} heartbeat{'s' if len(signals) != 1 else ''}, "
                           "with 187 normalized samples each.")
                for notice in result.notices:
                    st.warning(notice)
                if result.input_format == "prepared":
                    st.caption("Prepared heartbeat plot detected. The full extracted beat is used without paper-grid timing.")
                else:
                    st.caption(f"Detected large box: {result.grid_pixels:.1f} pixels · Paper speed: {result.paper_speed} mm/s · Extracted {len(signals)} complete heartbeats.")
                image_details = {"image_type": result.input_format, "experimental_image_result": True,
                                 "automatic_preparation": not manual, "rotation_degrees": result.rotation + rotation + tilt,
                                 "paper_speed_mm_s": result.paper_speed, "large_box_pixels": result.grid_pixels,
                                 "paper_speed_assumed": any("Paper speed assumed" in n for n in result.notices),
                                 "preparation_notices": " | ".join(result.notices)}
                st.caption("Image preparation is automatic. Inspect the selected trace below; use Advanced image settings if the extraction needs correction.")
                with st.expander("View selected trace and extraction", expanded=True):
                    preview = result.image.copy()
                    ImageDraw.Draw(preview).rectangle(result.bounds, outline=(0, 170, 100), width=4)
                    preview.thumbnail((1000, 500))
                    st.image(preview, caption=f"Selected trace in green. Estimated rotation: {result.rotation + rotation + tilt:.1f}°.")
                    overlay = result.trace.overlay.copy()
                    overlay.thumbnail((1100, 450))
                    st.image(overlay, caption="The cyan extraction must follow the waveform. Automatic checks cannot prove it is correct.")
                    if result.paper is not None:
                        import altair as alt
                        paper = result.paper
                        strip = pd.DataFrame({"Time (s)": np.arange(len(paper.signal)) / 125, "Amplitude": paper.signal})
                        points = strip.iloc[paper.peaks]
                        line = alt.Chart(strip).mark_line().encode(x="Time (s):Q", y="Amplitude:Q")
                        peaks = alt.Chart(points).mark_point(color="#D55E00", filled=True, size=55).encode(x="Time (s):Q", y="Amplitude:Q")
                        st.altair_chart((line + peaks).properties(height=180))
                        st.caption("Orange markers show detected R-peak candidates. Predictions below are for individual extracted beats, not the entire recording.")
                st.download_button("Download extracted heartbeat CSV (experimental)",
                                   pd.DataFrame(signals).to_csv(index=False, header=False),
                                   "extracted_heartbeats.csv", "text/csv", key="extracted_csv")
            except ECGImageError as error:
                signals = None
                st.error(f"Image could not be prepared: {error}")
        else:
            st.session_state["image_conversion"] = None
            st.session_state["image_upload_id"] = None

    else:
        if archive_path.exists():
            sample_index = st.selectbox("Sample heartbeat", range(5),
                                        format_func=lambda k: f"Sample {k + 1}", key="sample_heartbeat")
            signals = examples(archive_path, archive_path.stat().st_mtime_ns)[sample_index:sample_index + 1]
            st.caption("This is a held-out dataset example. Click Classify heartbeat to see what the model predicts.")
        else:
            st.warning("Sample heartbeats are unavailable. Upload your prepared heartbeat CSV instead.")


selected = 0
with input_panel:
    if signals is not None:
        with st.container(horizontal=True):
            st.badge(f"{len(signals):,} heartbeat{'s' if len(signals) != 1 else ''} loaded",
                     icon=":material/check_circle:", color="green")
            st.badge("187 samples / beat", color="gray")
        if len(signals) > 1:
            selected = int(st.number_input("Heartbeat row to preview", min_value=1,
                                           max_value=len(signals), value=1, key="preview_row")) - 1
    if not model_exists:
        st.warning("The trained ResNet is unavailable. Restore the configured local checkpoint before classifying.",
                   icon=":material/warning:")

prediction_key = None
if signals is not None and model_exists:
    prediction_key = (source + hashlib.sha256(signals.tobytes()).hexdigest()
                      + str(model_path.resolve()) + str(model_path.stat().st_mtime_ns))
saved = st.session_state["heartbeat_prediction"]
if prediction_key is None or (saved is not None and saved["key"] != prediction_key):
    st.session_state["heartbeat_prediction"] = None

with input_panel:
    button_label = "Classify all heartbeats" if signals is not None and len(signals) > 1 else "Classify heartbeat"
    classify_clicked = st.button(button_label, type="primary", icon=":material/analytics:",
                                 width="stretch", key="classify", disabled=prediction_key is None)
    if source == "Upload ECG image":
        st.caption("Supported images are prepared and classified automatically on upload.")
    elif signals is None:
        st.caption("Upload a prepared CSV, or choose Demo samples to explore the app.")
    else:
        st.caption("Classify the loaded signal to view its category and all five scores.")
    category_guide()

automatic_prediction = source == "Upload ECG image" and prediction_key is not None and st.session_state["heartbeat_prediction"] is None
if classify_clicked or automatic_prediction:
    try:
        with analysis_panel, st.spinner("Classifying your heartbeat…"):
            probabilities = predict_cnn(model, signals, torch.device("cpu"))
        st.session_state["heartbeat_prediction"] = {"key": prediction_key, "probabilities": probabilities,
                                                   "model_architecture": checkpoint["architecture"],
                                                   "model_checkpoint": str(model_path.relative_to(ROOT))}
    except (ValueError, KeyError, RuntimeError, OSError):
        with analysis_panel:
            st.error("The trained model could not classify this input. Check that the local model checkpoint is valid.")

saved = st.session_state["heartbeat_prediction"]
output = None
with analysis_panel:
    st.subheader("Signal workspace", icon=":material/monitoring:")
    if signals is None:
        st.info("Your heartbeat will appear here", icon=":material/ecg_heart:")
        empty_waveform()
        if source == "Upload ECG image":
            st.markdown("Upload an ECG strip photo on the left. Supported images are converted and classified automatically. "
                        "The preview shows the exact 187 values sent to the model.")
        else:
            st.markdown("Upload a prepared signal on the left, or switch to **Demo samples**. "
                        "The preview shows the exact 187 values sent to the model.")
        st.caption("1. Add an input  →  2. Inspect the waveform  →  3. Review the category scores")
    else:
        st.caption(f"Heartbeat {selected + 1:,} of {len(signals):,} · normalized amplitude · full prepared input")
        waveform_chart(signals[selected], waveform_view)
        if saved is not None and saved["key"] == prediction_key:
            probabilities = saved["probabilities"]
            predicted = probabilities.argmax(axis=1)
            category = int(predicted[selected])
            code = CLASS_CODES[category]
            uncertain = review_flags(probabilities)
            alternatives = np.argsort(-probabilities[selected], kind="stable")[:2]
            st.markdown("**Predicted category**")
            if image_details is not None:
                st.warning(f"Experimental image prediction: **{code} — {CLASS_NAMES[category]}**.",
                           icon=":material/science:")
                st.caption("This prediction depends on image extraction, calibration, and segmentation. "
                           "Accuracy on patient photos is unknown.")
            elif not uncertain[selected]:
                st.success(f"This heartbeat is classified as **{code} — {CLASS_NAMES[category]}**.",
                           icon=":material/check_circle:")
            if uncertain[selected]:
                st.warning(f"Uncertain prediction — review required. Leading category: **{code} — {CLASS_NAMES[category]}**.",
                           icon=":material/help:")
                st.caption("The model has not separated the alternatives clearly. "
                           + ("Check the selected trace, paper speed and extracted heartbeat; try a clearer image or the original signal CSV."
                              if image_details is not None else
                              "Check that this is one complete prepared heartbeat. Use the original signal if it is available."))
                st.markdown("Closest alternatives: " + " · ".join(
                    f"**{CLASS_CODES[k]} {probabilities[selected,k]:.1%}**" for k in alternatives))
            st.metric("Model score", f"{probabilities[selected, category]:.1%}")
            if checkpoint.get("score_temperature", 1.0) != 1.0:
                st.caption("Scores use temperature calibration fitted on prepared CSV validation beats. "
                           "They are not clinical certainty and have not been calibrated for patient photos.")
            else:
                st.caption("A model score is not overall accuracy or clinical certainty. These scores are not calibrated.")
            st.caption(f"Review policy: flag a top score below {REVIEW_THRESHOLD:.0%} or a top-two gap below {MINIMUM_MARGIN:.0%}. "
                       "These are research review rules, not medical thresholds.")
            st.markdown("**Scores across all five categories**")
            category_score_chart(probabilities[selected], category)
            if sample_index is not None:
                st.caption(f"Dataset reference for this demo sample: {CLASS_CODES[sample_index]}. "
                           "The reference was not passed to the model.")
            output = pd.DataFrame(probabilities, columns=[f"score_{c}" for c in CLASS_CODES])
            output.insert(0, "predicted_category", [CLASS_NAMES[k] for k in predicted])
            output.insert(0, "predicted_class", [CLASS_CODES[k] for k in predicted])
            output.insert(0, "heartbeat_row", np.arange(1, len(output) + 1))
            output["model_architecture"] = saved["model_architecture"]
            output["model_checkpoint"] = saved["model_checkpoint"]
            output["review_required"] = uncertain
            output["prediction_status"] = np.where(uncertain, "uncertain", "leading_category")
            output["score_temperature"] = float(checkpoint.get("score_temperature", 1.0))
            if image_details is not None:
                for field, value in image_details.items():
                    output[field] = value
        else:
            st.info("Waveform ready. Select Classify heartbeat to see its prediction.", icon=":material/arrow_back:")

if output is not None:
    with st.container(border=True, key="results_panel"):
        st.subheader("Results and export", icon=":material/download:")
        if len(output) > 1:
            st.caption(f"{len(output):,} heartbeats classified individually. Change the preview row to inspect a beat above.")
            st.dataframe(output, hide_index=True,
                         column_order=["heartbeat_row", "predicted_class", "prediction_status", "review_required",
                                       "predicted_category", *[f"score_{c}" for c in CLASS_CODES]],
                         column_config={f"score_{c}": st.column_config.NumberColumn(format="%.4f") for c in CLASS_CODES})
        else:
            st.caption("Export this prediction with all five model scores and the model identity.")
        st.download_button("Download prediction results", output.to_csv(index=False),
                           "heartbeat_predictions.csv", "text/csv", key="prediction_download",
                           icon=":material/download:")

st.caption("Educational research only. This model has not been clinically validated. "
           "A predicted category does not diagnose a patient.")
if model_exists:
    st.html('<div id="model-evaluation" class="pulse-kicker" style="margin-top:18px">MODEL PERFORMANCE / SAVED EVIDENCE</div>')
    model_evidence(model_path, checkpoint)
comparison_path = ROOT / "models/csv/comparison.json"
if comparison_path.exists():
    with st.expander("Earlier model comparison (test)", icon=":material/history:"):
        try:
            comparison = json.loads(comparison_path.read_text())
            st.caption("These test scores belong to the earlier CNN, tree, and voting experiments. "
                       "The active ResNet has separate validation results above.")
            st.caption(comparison["protocol"])
            st.dataframe(pd.DataFrame([
                {"Model": name.replace("_", " ").title(), "Test accuracy": result["test"]["accuracy"],
                 "Test macro F1": result["test"]["macro_f1"]}
                for name, result in comparison["results"].items()
            ]), hide_index=True,
                column_config={"Test accuracy": st.column_config.NumberColumn(format="%.4f"),
                               "Test macro F1": st.column_config.NumberColumn(format="%.4f")})
        except (OSError, ValueError, KeyError, TypeError):
            st.caption("Historical comparison results are unavailable.")
