
"""HTTP client for communicating with the FastAPI backend."""

import requests

from frontend.config import get_api_base_url, get_token


class APIError(Exception):
    """Represent an API communication or validation error."""

    pass


def _request(method: str, path: str, **kwargs):
    """Send an authenticated HTTP request to FastAPI."""

    headers = dict(kwargs.pop("headers", {}))

    token = get_token()

    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.request(
            method=method,
            url=f"{get_api_base_url()}{path}",
            headers=headers,
            timeout=30,
            **kwargs,
        )

    except requests.Timeout as exc:
        raise APIError(
            "The API request timed out. Please try again."
        ) from exc

    except requests.ConnectionError as exc:
        raise APIError(
            "Cannot connect to the API. Start FastAPI using: "
            "uvicorn backend.main:app --reload"
        ) from exc

    except requests.RequestException as exc:
        raise APIError(
            "An error occurred while communicating with the API."
        ) from exc

    if not response.ok:
        try:
            error_data = response.json()

            if isinstance(error_data, dict):
                detail = error_data.get("detail", response.text)
            else:
                detail = response.text

        except ValueError:
            detail = response.text

        raise APIError(str(detail))

    if response.status_code == 204:
        return None

    try:
        return response.json()

    except ValueError as exc:
        raise APIError(
            "The API returned an invalid JSON response."
        ) from exc


def register(email: str, full_name: str, password: str) -> dict:
    """Register a new user."""

    return _request(
        "POST",
        "/auth/register",
        json={
            "email": email,
            "full_name": full_name,
            "password": password,
        },
    )


def login(email: str, password: str) -> dict:
    """Authenticate an existing user."""

    return _request(
        "POST",
        "/auth/login",
        json={
            "email": email,
            "password": password,
        },
    )


def send_chat(
    question: str,
    conversation_id: str | None = None,
) -> dict:
    """Send a question to the enterprise chat endpoint."""

    return _request(
        "POST",
        "/chat/",
        json={
            "question": question,
            "conversation_id": conversation_id,
        },
    )


def upload_document(filename: str, content: bytes) -> dict:
    """Upload a document to the backend."""

    return _request(
        "POST",
        "/documents/upload",
        files={
            "file": (filename, content),
        },
    )


def get_traces(
    limit: int = 20,
    offset: int = 0,
) -> dict:
    """Retrieve a paginated list of the current user's traces."""

    return _request(
        "GET",
        "/traces/",
        params={
            "limit": limit,
            "offset": offset,
        },
    )


def get_trace(trace_id: str) -> dict:
    """Retrieve one execution trace with its workflow events."""

    return _request(
        "GET",
        f"/traces/{trace_id}",
    )
