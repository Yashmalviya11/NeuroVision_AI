"""Login gate. Credentials come from .streamlit/secrets.toml or environment variables."""
import hmac
import os
import time

import streamlit as st

from utils.brain3d import build_scene

MAX_ATTEMPTS = 5
LOCKOUT_SECONDS = 60


def _credentials():
    """Return (username, password, using_dev_defaults)."""
    try:
        return st.secrets["auth"]["username"], st.secrets["auth"]["password"], False
    except Exception:
        return (
            os.getenv("NEUROVISION_USER", "admin"),
            os.getenv("NEUROVISION_PASSWORD", "neurovision123"),
            True,
        )


def _check(username, password):
    user, pw, _ = _credentials()
    ok_user = hmac.compare_digest(username.encode(), user.encode())
    ok_pw = hmac.compare_digest(password.encode(), pw.encode())
    return ok_user and ok_pw


def login_gate():
    """Show the login form until the user signs in. Returns the username."""
    ss = st.session_state
    ss.setdefault("logged_in", False)
    ss.setdefault("username", "")
    ss.setdefault("failed_attempts", 0)
    ss.setdefault("locked_until", 0.0)

    if ss["logged_in"]:
        return ss["username"]

    _, _, using_defaults = _credentials()

    left, right = st.columns([1.15, 1], gap="large")

    with left:
        try:
            st.markdown(
                build_scene(height=480, duration=34, scan=False, hippo=True, bx=50, quality="Light", rings=False),
                unsafe_allow_html=True,
            )
        except Exception:
            pass  # the login form must work even if the animation cannot be drawn

    with right:
        st.write("")
        st.write("")
        st.markdown("# 🧠 NeuroVision AI")
        st.caption("Sign in to continue")

        if using_defaults:
            st.warning(
                "Development login is active. Copy `.streamlit/secrets.toml.example` "
                "to `.streamlit/secrets.toml` and set your own password."
            )

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in")

        if submitted:
            now = time.time()
            if now < ss["locked_until"]:
                wait = int(ss["locked_until"] - now) + 1
                st.error(f"Too many failed attempts. Try again in {wait} seconds.")
            elif _check(username, password):
                ss["logged_in"] = True
                ss["username"] = username
                ss["failed_attempts"] = 0
                st.rerun()
            else:
                ss["failed_attempts"] += 1
                if ss["failed_attempts"] >= MAX_ATTEMPTS:
                    ss["locked_until"] = now + LOCKOUT_SECONDS
                    ss["failed_attempts"] = 0
                    st.error(f"Too many failed attempts. Locked for {LOCKOUT_SECONDS} seconds.")
                else:
                    st.error("Incorrect username or password.")
    st.stop()


def logout_button():
    if st.button("Sign out"):
        st.session_state.clear()
        st.rerun()
