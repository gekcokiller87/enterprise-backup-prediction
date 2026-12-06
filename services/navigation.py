"""Role-aware navigation registry."""

import streamlit as st


def _page(path: str, title: str, icon: str, help_text: str) -> st.Page:
    return st.Page(path, title=title, icon=icon, help=help_text)


def build_navigation(role: str) -> dict[str, list[st.Page]]:
    overview = _page("pages/overview.py", "Overview", ":material/dashboard:", "Model readiness, performance highlights, and the production feature schema.")
    prediction = _page("pages/prediction.py", "Prediction", ":material/online_prediction:", "Score one backup job with the exact feature schema used by the trained pipeline.")
    batch = _page("pages/batch_prediction.py", "Batch prediction", ":material/upload_file:", "Validate and score multiple backup jobs from a CSV file, then download the results.")
    analytics = _page("pages/analytics.py", "Model analytics", ":material/analytics:", "Compare trained models, review feature importance, and inspect the selected model.")
    users = _page("pages/user_management.py", "User management", ":material/manage_accounts:", "Admin-only account, role, and access management for local users.")
    about = _page("pages/about.py", "About", ":material/info:", "Project scope, data limitations, model interpretation, and operational guidance.")
    if role == "Admin":
        return {"Workspace": [overview, prediction, batch, analytics], "Administration": [users, about]}
    if role == "Backup Operation":
        return {"Workspace": [overview, prediction, batch, analytics], "Support": [about]}
    return {"Workspace": [overview, prediction], "Support": [about]}
