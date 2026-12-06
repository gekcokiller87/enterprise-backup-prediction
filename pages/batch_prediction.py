from io import BytesIO

import pandas as pd
import streamlit as st

from services.model_service import FEATURES, predict, sample_template, validate_frame
from services.ui import page_header

page_header("Batch prediction", "Upload a CSV with the real model schema, validate it, and export scored results.", ":material/upload_file:")

template = sample_template()
st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"), "backup_prediction_template.csv", "text/csv", icon=":material/download:")
st.caption("Required columns: " + ", ".join(FEATURES))

upload = st.file_uploader("Backup jobs CSV", type=["csv"], key="batch_upload")
if upload is not None:
    try:
        uploaded = pd.read_csv(BytesIO(upload.getvalue()))
    except Exception as exc:
        st.error(f"The CSV could not be read: {exc}", icon=":material/error:")
        st.stop()
    clean, errors = validate_frame(uploaded)
    if errors:
        st.error("The upload is not ready for prediction.", icon=":material/error:")
        for error in errors:
            st.markdown(f"- {error}")
        st.stop()
    st.success(f"Validated {len(clean):,} rows against the production schema.", icon=":material/check_circle:")
    st.dataframe(clean.head(50), hide_index=True, width="stretch", alt="Preview of validated backup jobs awaiting scoring.")
    if st.button("Score all rows", icon=":material/play_arrow:", type="primary", key="score_batch"):
        results = predict(clean)
        st.session_state.batch_results = results

if "batch_results" in st.session_state:
    results = st.session_state.batch_results
    failed = int((results["Prediction"] == "Failed").sum())
    cards = st.columns(3)
    cards[0].metric("Jobs scored", f"{len(results):,}")
    cards[1].metric("Predicted failures", f"{failed:,}")
    cards[2].metric("Average failure probability", f"{results['Failure_Probability'].mean():.1%}")
    display = results.copy()
    display["Failure_Probability"] = display["Failure_Probability"].map(lambda value: f"{value:.2%}")
    display["Success_Probability"] = display["Success_Probability"].map(lambda value: f"{value:.2%}")
    st.dataframe(display, hide_index=True, width="stretch", alt="Scored backup jobs with outcome, probability, and risk level.")
    st.download_button("Download predictions", results.to_csv(index=False).encode("utf-8"), "backup_predictions.csv", "text/csv", icon=":material/download:", type="primary")
