import pandas as pd
import streamlit as st

from services.model_service import load_reference_data, predict
from services.ui import page_header, probability_label

page_header("Check one backup", "Enter the job details to estimate its chance of failure.", ":material/online_prediction:")
st.caption("For a real job, use its measured transfer speed and compression ratio. The prefilled values let you try a sample prediction.")
reference = load_reference_data()

with st.form("single_prediction"):
    with st.container(border=True):
        st.subheader("Job profile", icon=":material/backup:")
        a, b, c = st.columns(3)
        backup_type = a.selectbox("Backup type", sorted(reference["Backup_Type"].dropna().unique()), key="pred_backup_type")
        workload_type = b.selectbox("Workload type", sorted(reference["Workload_Type"].dropna().unique()), key="pred_workload_type")
        day = c.selectbox("Day of week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], key="pred_day")
        d, e, f = st.columns(3)
        size = d.number_input("Backup size (GB)", min_value=0.0, value=float(reference["Backup_Size_GB"].median()), format="%.3f", key="pred_size")
        throughput = e.number_input("Throughput (MB/s)", min_value=0.0, value=float(reference["Throughput_MBps"].median()), format="%.2f", key="pred_throughput")
        compression = f.number_input("Compression ratio", min_value=0.0, value=float(reference["Compression_Ratio"].median()), format="%.2f", key="pred_compression")
        g, h = st.columns(2)
        hour = g.slider("Backup hour", min_value=0, max_value=23, value=13, key="pred_hour")
        weekend = h.selectbox("Weekend", options=[0, 1], format_func=lambda value: "Yes" if value else "No", key="pred_weekend")
    submitted = st.form_submit_button("Run prediction", icon=":material/play_arrow:", width="stretch")

if submitted:
    frame = pd.DataFrame([{
        "Backup_Type": backup_type, "Workload_Type": workload_type, "Day_Of_Week": day,
        "Backup_Size_GB": size, "Throughput_MBps": throughput, "Compression_Ratio": compression,
        "Backup_Hour": hour, "Weekend": weekend,
    }])
    result = predict(frame).iloc[0]
    failure_probability = float(result["Failure_Probability"])
    if result["Prediction"] == "Failed":
        st.error("The model predicts a failed backup outcome.", icon=":material/error:")
    else:
        st.success("The model predicts a successful backup outcome.", icon=":material/check_circle:")
    cards = st.columns(3)
    cards[0].metric("Predicted outcome", result["Prediction"])
    cards[1].metric("Failure probability", probability_label(failure_probability))
    cards[2].metric("Risk level", result["Risk_Level"], help="Low: 30% or less. Medium: above 30% through 70%. High: above 70%.")
    st.progress(failure_probability, text=f"Estimated failure probability: {failure_probability:.1%}")
    st.caption("This prediction should be reviewed with current backup operations evidence before action is taken.")
