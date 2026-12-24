
"""Manage Streamlit session state and authentication.""" 

import streamlit as st


def get_api_base_url() -> str:
    """Return the FastAPI base URL."""
    import os

    return os.getenv(
        "FRONTEND_API_URL",
        "http://127.0.0.1:8000/api/v1",
    ).rstrip("/")


def get_token() -> str | None:
    """Get the logged-in user's access token."""
    return st.session_state.get("access_token")


def get_current_user() -> dict | None:
    """Get the logged-in user's information."""
    return st.session_state.get("current_user")


def set_authenticated(token: str, user: dict) -> None:
    """Store authentication details after successful login."""
    st.session_state["access_token"] = token
    st.session_state["current_user"] = user

    # Initialize chat state for the authenticated user.
    st.session_state.setdefault("conversation_id", None)
    st.session_state.setdefault("chat_history", [])


def logout() -> None:
    """Clear authentication and user-specific session data."""
    keys = [
        "access_token",
        "current_user",
        "conversation_id",
        "chat_history",
    ]

    for key in keys:
        st.session_state.pop(key, None)
