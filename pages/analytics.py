import pandas as pd
import streamlit as st

from services.model_service import ARTIFACT_DIR, load_metadata, load_metrics
from services.ui import page_header

page_header("Model analytics", "Transparent performance evidence for the trained candidate models and selected ensemble.", ":material/analytics:")
metadata = load_metadata()
metrics = load_metrics()
rows = []
for name, values in metrics.items():
    rows.append({"Model": name, "Accuracy": values["accuracy"], "Precision": values["precision"], "Recall": values["recall"], "F1": values["f1"], "ROC-AUC": values["roc_auc"], "CV F1": values.get("cv_f1_mean")})
comparison = pd.DataFrame(rows).sort_values("F1", ascending=False)
st.badge(f"Selected: {metadata['best_model']}", icon=":material/check_circle:", color="green")
st.dataframe(comparison.style.format({column: "{:.2%}" for column in comparison.columns if column != "Model"}), hide_index=True, width="stretch", alt="Voting Classifier and Gradient Boosting lead held-out F1 among five candidates.")

left, right = st.columns(2)
with left:
    st.subheader("Held-out F1 comparison", icon=":material/bar_chart:")
    st.bar_chart(comparison.set_index("Model")["F1"], horizontal=True, alt="Voting Classifier and Gradient Boosting share the highest held-out F1 score.")
with right:
    st.subheader("Feature importance", icon=":material/leaderboard:")
    importance = pd.read_csv(ARTIFACT_DIR / "feature_importance.csv")
    st.dataframe(importance, hide_index=True, width="stretch", alt="Backup size is the strongest recorded feature importance in the saved analysis.")

selected = metrics[metadata["best_model"]]
matrix = selected["confusion_matrix"]
st.subheader("Selected model confusion matrix", icon=":material/grid_view:")
st.table(pd.DataFrame(matrix, index=["Actual success", "Actual failed"], columns=["Predicted success", "Predicted failed"]), alt="The selected model correctly identified 246 successes and 17 failures in the held-out test set.")
