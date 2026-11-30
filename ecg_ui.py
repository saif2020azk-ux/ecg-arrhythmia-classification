"""Native Streamlit charts and model evidence for the heartbeat workspace."""
from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ecg_pipeline import CLASS_CODES, CLASS_NAMES, ROOT, file_hash

TEAL = "#246C51"


def waveform_chart(signal, renderer):
    """Inspect the exact model input in the HTML/canvas viewer."""
    from ecg_frontend import interactive_waveform
    interactive_waveform(signal, renderer)


def category_score_chart(probabilities, predicted_index):
    """Use a common 0–100% scale and highlight the predicted category."""
    from ecg_frontend import probability_bars
    probability_bars(probabilities, predicted_index)


def category_guide():
    with st.expander("What do N, S, V, F and Q mean?", icon=":material/info:"):
        st.markdown("**N** · Normal-category group  \n"
                    "**S** · Supraventricular ectopic  \n"
                    "**V** · Ventricular ectopic  \n"
                    "**F** · Fusion  \n"
                    "**Q** · Unclassifiable / paced")
        st.caption("These are dataset heartbeat categories. N does not establish that a patient is healthy; "
                   "Q is not a general noise or image-quality detector.")


def matching_benchmark(model_path, checkpoint):
    """Read a completed, separately recorded evaluation for these exact weights."""
    directory = ROOT / "reports/deep_learning" / model_path.parent.name / "benchmark"
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        evaluation = json.loads((directory / f"{checkpoint['architecture']}_test_metrics.json").read_text())
        if not isinstance(manifest, dict) or not isinstance(evaluation, dict):
            raise ValueError("Benchmark evidence must contain objects.")
        if (manifest["status"] != "complete"
                or manifest["architecture"] != checkpoint["architecture"]
                or manifest["class_codes"] != CLASS_CODES
                or manifest["dataset_sha256"] != checkpoint["dataset_sha256"]
                or manifest["checkpoint_epoch"] != checkpoint["epoch"]
                or manifest["checkpoint_sha256"] != file_hash(model_path)):
            raise ValueError("The benchmark does not match the active checkpoint.")
        for field in ("accuracy", "macro_f1"):
            value = float(evaluation[field])
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Benchmark scores must be finite values between zero and one.")
            if not np.isclose(value, float(manifest[f"test_{field}"]), rtol=0, atol=1e-10):
                raise ValueError("Benchmark metrics and manifest disagree.")
            evaluation[field] = value
        if (not isinstance(manifest["test_count"], int) or isinstance(manifest["test_count"], bool)
                or manifest["test_count"] <= 0):
            raise ValueError("The benchmark must contain test beats.")
        return manifest, evaluation
    except (OSError, ValueError, KeyError, TypeError):
        return None


def evaluation_breakdown(evaluation, partition):
    """Show available class and confusion details from the matching report."""
    per_class = evaluation.get("per_class", {})
    if not isinstance(per_class, dict):
        return
    macro = per_class.get("macro avg", {})
    if isinstance(macro, dict) and all(name in macro for name in ("precision", "recall")):
        try:
            values = np.asarray([macro["precision"], macro["recall"]], dtype=float)
        except (ValueError, TypeError):
            values = np.asarray([np.nan, np.nan])
        if np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all():
            st.markdown(f"{partition} macro precision: **{values[0]:.2%}** · "
                        f"{partition} macro recall: **{values[1]:.2%}**")
    if all(isinstance(per_class.get(code), dict)
           and all(field in per_class[code] for field in ("precision", "recall", "f1-score", "support"))
           for code in CLASS_CODES):
        try:
            rows = [{"Category": code, "Precision": float(per_class[code]["precision"]),
                     "Recall": float(per_class[code]["recall"]), "F1": float(per_class[code]["f1-score"]),
                     "Support": int(per_class[code]["support"])} for code in CLASS_CODES]
            numeric = np.asarray([[row[name] for name in ("Precision", "Recall", "F1")] for row in rows])
            valid = (np.isfinite(numeric).all() and ((0 <= numeric) & (numeric <= 1)).all()
                     and all(row["Support"] >= 0 for row in rows))
        except (ValueError, TypeError, OverflowError):
            valid = False
        if valid:
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         column_config={name: st.column_config.NumberColumn(format="%.4f")
                                        for name in ("Precision", "Recall", "F1")})
            st.caption("Class precision, recall and F1 range from 0 to 1. Support is the number of actual beats.")
    if "confusion_matrix" not in evaluation:
        return
    try:
        matrix = np.asarray(evaluation["confusion_matrix"], dtype=float)
    except (ValueError, TypeError):
        return
    if (matrix.shape != (len(CLASS_CODES), len(CLASS_CODES)) or not np.isfinite(matrix).all()
            or (matrix < 0).any() or not np.equal(matrix, np.floor(matrix)).all()):
        return
    support = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(matrix, support, out=np.zeros_like(matrix), where=support != 0)
    data = pd.DataFrame([
        {"Actual": actual, "Predicted": predicted, "Count": int(matrix[i, j]),
         "Row fraction": float(percentages[i, j])}
        for i, actual in enumerate(CLASS_CODES) for j, predicted in enumerate(CLASS_CODES)
    ])
    base = alt.Chart(data).encode(
        x=alt.X("Predicted:N", sort=CLASS_CODES, title="Predicted category", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Actual:N", sort=CLASS_CODES, title="Actual category"),
        tooltip=["Actual:N", "Predicted:N", alt.Tooltip("Count:Q", format=","),
                 alt.Tooltip("Row fraction:Q", format=".1%", title="Within actual category")],
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Row fraction:Q", title="Within actual category",
                        scale=alt.Scale(domain=[0, 1], range=["#F1F6F8", TEAL]),
                        legend=alt.Legend(format="%")))
    labels = base.mark_text(fontSize=12).encode(
        text=alt.Text("Count:Q", format=","),
        color=alt.condition("datum['Row fraction'] > 0.55", alt.value("white"), alt.value("#17354A")))
    st.markdown("**Confusion matrix**")
    st.altair_chart((cells + labels).properties(height=280, title=f"{partition} confusion matrix")
                    .configure_view(strokeWidth=0))
    st.caption("Rows are actual categories; columns are predictions. Cells show beat counts. "
               "Colour shows the fraction within each actual category; hover for its percentage.")


def model_evidence(model_path, checkpoint):
    """Show metrics only when their run identity matches the active checkpoint."""
    architecture = checkpoint["architecture"]
    benchmark = matching_benchmark(model_path, checkpoint)
    with st.expander("Active model evaluation (validation)", icon=":material/query_stats:"):
        try:
            evaluation = json.loads((model_path.parent / f"{architecture}_validation_metrics.json").read_text())
            run = json.loads((model_path.parent / "manifest.json").read_text())
            if (run["architecture"] != architecture
                    or run["dataset_sha256"] != checkpoint["dataset_sha256"]
                    or run["best_epoch"] != checkpoint["epoch"]):
                raise ValueError("The validation report does not match the active checkpoint.")
            st.markdown(f"Validation accuracy: **{evaluation['accuracy']:.2%}** · "
                        f"Validation macro F1: **{evaluation['macro_f1']:.4f}**")
            st.caption(f"{run['validation_count']:,} validation beats · checkpoint epoch {checkpoint['epoch']}. "
                       "Validation data selected this checkpoint; these scores are not an independent test estimate.")
            if benchmark is not None or run.get("test_evaluated"):
                st.caption("A separately recorded test evaluation is available for this run. "
                           "The figures above remain validation results. Image/photo accuracy is unknown.")
            else:
                st.caption("Test accuracy has not been evaluated for this ResNet. Image/photo accuracy is unknown.")
            evaluation_breakdown(evaluation, "Validation")
            st.caption("Prepared CSV beats have no patient IDs, so independence between patients is unverified.")
        except (OSError, ValueError, KeyError, TypeError):
            st.caption("Matching validation results are unavailable for the active checkpoint.")
    if benchmark is not None:
        manifest, evaluation = benchmark
        with st.expander("Active model benchmark (test)", icon=":material/fact_check:"):
            st.markdown(f"Test accuracy: **{evaluation['accuracy']:.2%}** · "
                        f"Test macro F1: **{evaluation['macro_f1']:.4f}**")
            st.caption(f"{manifest['test_count']:,} supplied test beats · checkpoint epoch {checkpoint['epoch']}. "
                       "The checkpoint was frozen before this separately recorded evaluation.")
            st.caption("This is an already-inspected CSV benchmark. Patient independence and real-photo "
                       "accuracy are unverified; these scores do not establish clinical performance.")
            evaluation_breakdown(evaluation, "Test")
