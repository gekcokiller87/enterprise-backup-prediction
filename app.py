"""Enterprise Backup Intelligence Streamlit entrypoint."""

import streamlit as st

from auth import authenticate
from services.navigation import build_navigation
from services.ui import render_login, render_sidebar_user


st.set_page_config(
    page_title="Enterprise Backup Intelligence",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    def login_page() -> None:
        credentials = render_login()
        if st.button("Try the public demo", icon=":material/play_arrow:"):
            st.session_state.user = {"username": "guest", "name": "Demo visitor", "role": "User"}
            st.rerun()
        if credentials:
            user = authenticate(*credentials)
            if user is None:
                st.error("The username or password is incorrect, or this account is disabled.")
            else:
                st.session_state.user = user
                st.rerun()

    st.navigation(
        [st.Page(login_page, title="Sign in", icon=":material/login:")],
        position="hidden",
    ).run()
    st.stop()

render_sidebar_user(st.session_state.user)
if st.sidebar.button("Sign out", icon=":material/logout:", width="stretch", key="sign_out"):
    st.session_state.user = None
    st.rerun()

current_page = st.navigation(build_navigation(st.session_state.user["role"]))
current_page.run()
