import pandas as pd
import streamlit as st

from auth import add_user, load_users, reset_password, set_user_status, update_role
from services.ui import page_header

if st.session_state.user["role"] != "Admin":
    st.error("Administrator access is required for this page.", icon=":material/lock:")
    st.stop()

page_header("User management", "Manage local prototype accounts and role-based access. Firebase is not connected.", ":material/manage_accounts:")
users = load_users()
table = pd.DataFrame([
    {"Username": username, "Name": details.get("name", username), "Email": details.get("email", ""), "Role": details.get("role", "User"), "Status": "Enabled" if details.get("enabled", True) else "Disabled"}
    for username, details in users.items()
])
st.dataframe(table, hide_index=True, width="stretch", alt="Local user accounts with assigned roles and enabled status.")

create_tab, manage_tab = st.tabs(["Create account", "Manage account"])
with create_tab:
    with st.form("create_user"):
        username = st.text_input("Username", key="new_username")
        name = st.text_input("Display name", key="new_name")
        email = st.text_input("Email", key="new_email")
        role = st.selectbox("Role", ["User", "Backup Operation", "Admin"], key="new_role")
        password = st.text_input("Temporary password", type="password", key="new_password")
        create = st.form_submit_button("Create account", icon=":material/person_add:")
    if create:
        ok, message = add_user(username, name, email, password, role)
        (st.success if ok else st.error)(message)
        if ok:
            st.rerun()

with manage_tab:
    editable = [username for username in users if username != "admin"]
    if not editable:
        st.caption("Create a non-default account before using account management controls.")
    else:
        selected = st.selectbox("Account", editable, key="managed_user")
        current = users[selected]
        col1, col2 = st.columns(2)
        new_role = col1.selectbox("Assigned role", ["User", "Backup Operation", "Admin"], index=["User", "Backup Operation", "Admin"].index(current.get("role", "User")), key="managed_role")
        enabled = col2.toggle("Account enabled", value=current.get("enabled", True), key="managed_enabled")
        actions = st.container(horizontal=True)
        if actions.button("Save access", icon=":material/save:", key="save_access"):
            role_ok, role_message = update_role(selected, new_role)
            status_ok, status_message = set_user_status(selected, enabled)
            if role_ok and status_ok:
                st.success("Account access updated.")
                st.rerun()
            else:
                st.error(role_message if not role_ok else status_message)
        new_password = st.text_input("New password", type="password", key="managed_password")
        if st.button("Reset password", icon=":material/password:", key="reset_password"):
            ok, message = reset_password(selected, new_password)
            (st.success if ok else st.error)(message)
