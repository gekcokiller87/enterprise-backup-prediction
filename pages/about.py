import streamlit as st

from services.model_service import load_metadata
from services.ui import page_header

page_header("About this system", "Scope, interpretation, and limitations for the FYP prototype.", ":material/info:")
metadata = load_metadata()

with st.container(border=True):
    st.subheader("Research objective", icon=":material/school:")
    st.markdown(metadata["project"] + ".")
    st.markdown("The application applies the saved ensemble pipeline to operational backup attributes and presents the resulting failure risk to authorized users.")

with st.container(border=True):
    st.subheader("Important limitations", icon=":material/warning:")
    st.markdown(
        "- Throughput and compression ratio can be post-start or post-execution signals; frame results accordingly.\n"
        "- The model was evaluated on the available dataset and may not generalize to different infrastructure.\n"
        "- Predictions do not replace operator review, backup logs, or recovery testing.\n"
        "- Firebase and external identity services are deliberately excluded from this stable ML-connected release."
    )

with st.container(border=True):
    st.subheader("Training summary", icon=":material/database:")
    st.markdown(f"**Training records:** {metadata['training_rows']:,}  \n**Success records:** {metadata['success_records']:,}  \n**Failed records:** {metadata['failed_records']:,}  \n**Selected model:** {metadata['best_model']}")
