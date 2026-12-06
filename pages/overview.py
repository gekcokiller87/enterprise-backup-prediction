import pandas as pd
import streamlit as st

from services.model_service import FEATURES, load_metadata, load_metrics, load_model
from services.ui import page_header

page_header("Operations overview", "The deployed artifact, training evidence, and production input contract in one place.", ":material/dashboard:")

metadata = load_metadata()
metrics = load_metrics()[metadata["best_model"]]
load_model()

status_row = st.container(horizontal=True, horizontal_alignment="left")
with status_row:
    st.badge("Model ready", icon=":material/check_circle:", color="green")
    st.badge(metadata["best_model"], icon=":material/hub:", color="blue")
    st.badge(f"{metadata['training_rows']:,} training records", icon=":material/database:", color="gray")

cards = st.columns(4)
cards[0].metric("Test accuracy", f"{metrics['accuracy']:.2%}")
cards[1].metric("Failure recall", f"{metrics['recall']:.2%}")
cards[2].metric("Failure F1", f"{metrics['f1']:.2%}")
cards[3].metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")

left, right = st.columns([1.35, 1])
with left:
    with st.container(border=True):
        st.subheader("Production feature schema", icon=":material/schema:")
        feature_table = pd.DataFrame(
            {
                "Feature": FEATURES,
                "Type": ["Category", "Category", "Category", "Number", "Number", "Number", "Integer", "Binary"],
                "Operational meaning": [
                    "Backup strategy", "Protected workload", "Scheduled weekday", "Backup data volume", "Observed transfer rate", "Observed compression ratio", "Scheduled hour (0–23)", "Weekend flag (0 or 1)",
                ],
            }
        )
        st.dataframe(feature_table, hide_index=True, width="stretch", alt="The eight fields required by the deployed model.")
with right:
    with st.container(border=True):
        st.subheader("Decision context", icon=":material/lightbulb:")
        st.markdown(
            "The model estimates the probability that a backup job will **fail**. "
            "Predictions are operational decision support, not an automated approval or scheduling decision."
        )
        st.warning(
            "Throughput and compression ratio may only be known after a job begins. "
            "Describe predictions using these fields as operational or in-flight predictions.",
            icon=":material/warning:",
        )
        st.caption("Target mapping: Success = 0 · Failed = 1")
