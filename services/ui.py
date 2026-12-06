"""Reusable native Streamlit UI patterns."""

from typing import Any

import streamlit as st


def render_login() -> tuple[str, str] | None:
    _, center, _ = st.columns([1, 1.2, 1])
    with center:
        st.space("large")
        with st.container(border=True):
            st.title("Backup intelligence", icon=":material/shield:")
            st.caption("Enterprise backup outcome prediction powered by the trained ensemble pipeline.")
            with st.form("login_form"):
                username = st.text_input("Username", autocomplete="username")
                password = st.text_input("Password", type="password", autocomplete="current-password")
                submitted = st.form_submit_button("Sign in", icon=":material/login:", width="stretch")
            st.caption("Local authentication only. Firebase is intentionally not connected.")
        return (username.strip(), password) if submitted else None


def render_sidebar_user(user: dict[str, Any]) -> None:
    with st.sidebar:
        st.subheader("Enterprise Backup AI", icon=":material/shield:")
        st.caption("Decision support for backup operations")
        with st.container(border=True):
            st.markdown(f"**{user['name']}**")
            st.caption(user.get("email") or user["username"])
            st.badge(user["role"], icon=":material/badge:", color="blue")


def page_header(title: str, subtitle: str, icon: str) -> None:
    st.title(title, icon=icon)
    st.caption(subtitle)


def probability_label(value: float) -> str:
    return f"{value:.1%}"
