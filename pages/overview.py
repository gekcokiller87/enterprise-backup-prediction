import streamlit as st

from services.model_service import load_metadata, load_metrics
from services.ui import page_header

page_header(
    "Backup risk overview",
    "Estimate the chance of a backup failure and decide which jobs to review first.",
    ":material/dashboard:",
)

can_batch = st.session_state.user["role"] in {"Admin", "Backup Operation"}
single_card, batch_card = st.columns(2) if can_batch else (st.container(), None)
with single_card:
    with st.container(border=True):
        st.subheader("Check one backup")
        st.write("Enter the job details to see its estimated chance of failure.")
        st.page_link("pages/prediction.py", label="Check one backup", icon=":material/arrow_forward:")

if batch_card is not None:
    with batch_card:
        with st.container(border=True):
            st.subheader("Check several backups")
            st.write("Upload a CSV to review multiple jobs and download their results.")
            st.page_link("pages/batch_prediction.py", label="Open batch prediction", icon=":material/upload_file:")

st.subheader("Before you start")
st.write(
    "Have the job type, workload, schedule, backup size, transfer speed, and compression ratio ready. "
    "Transfer speed and compression ratio may only be available after the backup starts."
)

st.subheader("How to read the result")
st.write(
    "A higher failure probability means the job deserves a closer look. "
    "Check the backup logs and job settings before deciding what to do."
)

with st.expander("Model performance on past jobs"):
    metadata = load_metadata()
    metrics = load_metrics()[metadata["best_model"]]
    accuracy, recall = st.columns(2)
    accuracy.metric("Jobs classified correctly", f"{metrics['accuracy']:.1%}")
    recall.metric("Actual failures detected", f"{metrics['recall']:.1%}")
    st.caption("These scores come from a held-out test set. Performance may differ on new jobs.")
    if can_batch:
        st.page_link("pages/analytics.py", label="See full model analytics", icon=":material/analytics:")
