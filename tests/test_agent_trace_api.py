
"""Integration and security tests for the agent observability API."""

from datetime import datetime, timedelta, timezone

from backend.models.user import Role, User
from backend.repositories.conversation_repository import create_conversation
from backend.security.jwt_handler import create_access_token
from backend.services.agent_trace_service import (
    start_execution_trace,
    start_node_event,
)


def create_test_user(
    db_session,
    *,
    email: str,
    tenant_id: str,
    role_name: str = "user",
) -> User:
    """Create a test user with the requested role."""

    role = db_session.query(Role).filter(Role.name == role_name).first()

    if role is None:
        role = Role(name=role_name)
        db_session.add(role)
        db_session.flush()

    user = User(
        email=email,
        full_name="Trace API Test User",
        hashed_password="not-used-in-this-test",
        tenant_id=tenant_id,
        is_active=True,
        roles=[role],
    )

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    return user


def get_auth_headers(user: User) -> dict[str, str]:
    """Create JWT authorization headers for a test user."""

    token = create_access_token(
        subject=str(user.id),
        tenant_id=user.tenant_id,
    )

    return {"Authorization": f"Bearer {token}"}


def create_test_trace(
    db_session,
    user: User,
    *,
    conversation_id: str,
    started_at: datetime | None = None,
):
    """Create a conversation and its execution trace."""

    conversation = create_conversation(
        db_session,
        conversation_id=conversation_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    trace = start_execution_trace(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    if started_at is not None:
        trace.started_at = started_at

    db_session.commit()
    db_session.refresh(trace)

    return trace


def test_list_traces_requires_authentication(client):
    """The trace list must reject requests without a JWT."""

    response = client.get("/api/v1/traces/")

    assert response.status_code == 401


def test_trace_detail_requires_authentication(client):
    """Trace details must reject requests without a JWT."""

    response = client.get("/api/v1/traces/some-trace-id")

    assert response.status_code == 401


def test_list_traces_requires_chat_permission(
    client,
    db_session,
):
    """A user without chat permission cannot list traces."""

    user = create_test_user(
        db_session,
        email="no_permission@example.com",
        tenant_id="tenant-no-permission",
    )

    # Create a role that has no permissions.
    restricted_role = Role(name="trace-restricted")
    db_session.add(restricted_role)
    db_session.commit()

    user.roles = [restricted_role]
    db_session.commit()

    response = client.get(
        "/api/v1/traces/",
        headers=get_auth_headers(user),
    )

    assert response.status_code == 403


def test_list_traces_returns_only_current_users_traces(
    client,
    db_session,
):
    """The list must exclude other users and other tenants."""

    owner = create_test_user(
        db_session,
        email="trace_owner@example.com",
        tenant_id="tenant-shared",
    )

    another_user = create_test_user(
        db_session,
        email="trace_another_user@example.com",
        tenant_id="tenant-shared",
    )

    another_tenant_user = create_test_user(
        db_session,
        email="trace_other_tenant@example.com",
        tenant_id="tenant-different",
    )

    owner_trace = create_test_trace(
        db_session,
        owner,
        conversation_id="owner-conversation",
    )

    create_test_trace(
        db_session,
        another_user,
        conversation_id="another-user-conversation",
    )

    create_test_trace(
        db_session,
        another_tenant_user,
        conversation_id="other-tenant-conversation",
    )

    response = client.get(
        "/api/v1/traces/",
        headers=get_auth_headers(owner),
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["total"] == 1
    assert len(response_data["items"]) == 1
    assert response_data["items"][0]["trace_id"] == owner_trace.trace_id


def test_list_traces_supports_pagination(
    client,
    db_session,
):
    """The trace list must support limit and offset."""

    user = create_test_user(
        db_session,
        email="pagination_user@example.com",
        tenant_id="tenant-pagination",
    )

    base_time = datetime(2025, 1, 1, tzinfo=timezone.utc)

    created_traces = []

    for index in range(3):
        trace = create_test_trace(
            db_session,
            user,
            conversation_id=f"pagination-conversation-{index}",
            started_at=base_time + timedelta(seconds=index),
        )
        created_traces.append(trace)

    headers = get_auth_headers(user)

    first_response = client.get(
        "/api/v1/traces/?limit=2&offset=0",
        headers=headers,
    )

    second_response = client.get(
        "/api/v1/traces/?limit=2&offset=2",
        headers=headers,
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    first_data = first_response.json()
    second_data = second_response.json()

    assert first_data["total"] == 3
    assert first_data["limit"] == 2
    assert first_data["offset"] == 0
    assert len(first_data["items"]) == 2

    assert second_data["total"] == 3
    assert second_data["limit"] == 2
    assert second_data["offset"] == 2
    assert len(second_data["items"]) == 1

    first_ids = {
        item["trace_id"] for item in first_data["items"]
    }
    second_ids = {
        item["trace_id"] for item in second_data["items"]
    }

    assert first_ids.isdisjoint(second_ids)

    # Newest traces must appear first.
    assert first_data["items"][0]["trace_id"] == created_traces[2].trace_id
    assert first_data["items"][1]["trace_id"] == created_traces[1].trace_id
    assert second_data["items"][0]["trace_id"] == created_traces[0].trace_id


def test_list_traces_rejects_invalid_pagination(
    client,
    db_session,
):
    """Invalid pagination parameters must return HTTP 422."""

    user = create_test_user(
        db_session,
        email="invalid_pagination@example.com",
        tenant_id="tenant-invalid-pagination",
    )

    headers = get_auth_headers(user)

    invalid_limit = client.get(
        "/api/v1/traces/?limit=101",
        headers=headers,
    )

    invalid_offset = client.get(
        "/api/v1/traces/?offset=-1",
        headers=headers,
    )

    assert invalid_limit.status_code == 422
    assert invalid_offset.status_code == 422


def test_get_trace_returns_details_and_node_events(
    client,
    db_session,
):
    """Trace details must include the associated workflow events."""

    user = create_test_user(
        db_session,
        email="trace_detail@example.com",
        tenant_id="tenant-detail",
    )

    trace = create_test_trace(
        db_session,
        user,
        conversation_id="detail-conversation",
    )

    event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    db_session.commit()
    db_session.refresh(event)

    response = client.get(
        f"/api/v1/traces/{trace.trace_id}",
        headers=get_auth_headers(user),
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["trace_id"] == trace.trace_id
    assert response_data["conversation_id"] == trace.conversation_id
    assert response_data["execution_status"] == "running"

    assert len(response_data["events"]) == 1

    event_data = response_data["events"][0]

    assert event_data["id"] == event.id
    assert event_data["node_name"] == "retrieval"
    assert event_data["event_status"] == "running"
    assert event_data["attempt_number"] == 1


def test_user_cannot_access_another_users_trace(
    client,
    db_session,
):
    """A user must not access another user's trace."""

    owner = create_test_user(
        db_session,
        email="private_trace_owner@example.com",
        tenant_id="tenant-private",
    )

    another_user = create_test_user(
        db_session,
        email="private_trace_other@example.com",
        tenant_id="tenant-private",
    )

    trace = create_test_trace(
        db_session,
        owner,
        conversation_id="private-owner-conversation",
    )

    response = client.get(
        f"/api/v1/traces/{trace.trace_id}",
        headers=get_auth_headers(another_user),
    )

    assert response.status_code == 404


def test_user_cannot_access_another_tenants_trace(
    client,
    db_session,
):
    """A user must not access traces belonging to another tenant."""

    owner = create_test_user(
        db_session,
        email="tenant_trace_owner@example.com",
        tenant_id="tenant-owner",
    )

    another_tenant_user = create_test_user(
        db_session,
        email="tenant_trace_other@example.com",
        tenant_id="tenant-other",
    )

    trace = create_test_trace(
        db_session,
        owner,
        conversation_id="tenant-owner-conversation",
    )

    response = client.get(
        f"/api/v1/traces/{trace.trace_id}",
        headers=get_auth_headers(another_tenant_user),
    )

    assert response.status_code == 404


def test_get_unknown_trace_returns_404(
    client,
    db_session,
):
    """Unknown trace IDs must return HTTP 404."""

    user = create_test_user(
        db_session,
        email="unknown_trace_user@example.com",
        tenant_id="tenant-unknown",
    )

    response = client.get(
        "/api/v1/traces/unknown-trace-id",
        headers=get_auth_headers(user),
    )

    assert response.status_code == 404


def test_trace_response_does_not_expose_chat_content(
    client,
    db_session,
):
    """Trace responses must not expose questions or generated answers."""

    user = create_test_user(
        db_session,
        email="trace_privacy@example.com",
        tenant_id="tenant-privacy",
    )

    trace = create_test_trace(
        db_session,
        user,
        conversation_id="privacy-conversation",
    )

    response = client.get(
        f"/api/v1/traces/{trace.trace_id}",
        headers=get_auth_headers(user),
    )

    assert response.status_code == 200

    response_data = response.json()

    assert "question" not in response_data
    assert "answer" not in response_data
    assert "messages" not in response_data
    assert "conversation_history" not in response_data
