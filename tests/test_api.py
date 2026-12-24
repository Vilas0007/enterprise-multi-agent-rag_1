
"""Integration and security tests for the chat API."""

from backend.models.audit_log import AuditLog
from backend.models.user import Role, User
from backend.security.jwt_handler import create_access_token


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
        full_name="API Test User",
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


def test_authenticated_chat_request(
    client,
    db_session,
    monkeypatch,
):
    """A successful authenticated chat request is audited."""

    user = create_test_user(
        db_session,
        email="chat_user@example.com",
        tenant_id="tenant-api-1",
    )

    expected_user_id = user.id
    expected_tenant_id = user.tenant_id

    captured_arguments = {}

    def fake_answer_chat(**kwargs):
        captured_arguments["user_id"] = kwargs["user"].id
        captured_arguments["tenant_id"] = kwargs["user"].tenant_id
        captured_arguments["question"] = kwargs["question"]
        captured_arguments["conversation_id"] = kwargs["conversation_id"]

        return {
            "answer": "Hello! How can I help you?",
            "conversation_id": "conversation-api-123",
            "status": "success",
        }

    monkeypatch.setattr(
        "backend.api.v1.endpoints.chat.answer_chat",
        fake_answer_chat,
    )

    response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Hello",
            "conversation_id": "conversation-api-123",
        },
        headers=get_auth_headers(user),
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["answer"] == "Hello! How can I help you?"
    assert response_data["conversation_id"] == "conversation-api-123"
    assert response_data["status"] == "success"
    assert response_data["documents"] == []
    assert response_data["citations"] == []

    # Verify authenticated identity forwarding.
    assert captured_arguments["user_id"] == expected_user_id
    assert captured_arguments["tenant_id"] == expected_tenant_id
    assert captured_arguments["question"] == "Hello"
    assert captured_arguments["conversation_id"] == "conversation-api-123"

    # Verify successful audit logging.
    audit_log = (
        db_session.query(AuditLog)
        .filter(
            AuditLog.user_id == expected_user_id,
            AuditLog.tenant_id == expected_tenant_id,
            AuditLog.action == "chat.completed",
        )
        .first()
    )

    assert audit_log is not None
    assert audit_log.detail == "Chat request completed successfully."

    # Verify the old generic audit action is not created.
    old_audit_log = (
        db_session.query(AuditLog)
        .filter(
            AuditLog.user_id == expected_user_id,
            AuditLog.action == "chat.requested",
        )
        .first()
    )

    assert old_audit_log is None


def test_failed_chat_request_is_audited_as_failed(
    client,
    db_session,
    monkeypatch,
):
    """A failed chat response must not be audited as successful."""

    user = create_test_user(
        db_session,
        email="failed_chat@example.com",
        tenant_id="tenant-api-failed",
    )

    def fake_answer_chat(**kwargs):
        return {
            "answer": (
                "An internal error occurred while processing your request."
            ),
            "conversation_id": "conversation-failed-123",
            "status": "error",
        }

    monkeypatch.setattr(
        "backend.api.v1.endpoints.chat.answer_chat",
        fake_answer_chat,
    )

    response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Find the company policy.",
            "conversation_id": "conversation-failed-123",
        },
        headers=get_auth_headers(user),
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["status"] == "error"
    assert response_data["conversation_id"] == "conversation-failed-123"

    # Verify failed audit logging.
    failed_audit = (
        db_session.query(AuditLog)
        .filter(
            AuditLog.user_id == user.id,
            AuditLog.tenant_id == user.tenant_id,
            AuditLog.action == "chat.failed",
        )
        .first()
    )

    assert failed_audit is not None
    assert failed_audit.detail == "Chat request processing failed."

    # A failed request must not create a successful audit entry.
    successful_audit = (
        db_session.query(AuditLog)
        .filter(
            AuditLog.user_id == user.id,
            AuditLog.action == "chat.completed",
        )
        .first()
    )

    assert successful_audit is None


def test_chat_rejects_user_without_chat_permission(
    client,
    db_session,
    monkeypatch,
):
    """A user without chat:use permission must receive HTTP 403."""

    user = create_test_user(
        db_session,
        email="no_chat_permission@example.com",
        tenant_id="tenant-api-2",
        role_name="no_chat",
    )

    def unexpected_answer_chat(**kwargs):
        raise AssertionError("Chat service must not be called.")

    monkeypatch.setattr(
        "backend.api.v1.endpoints.chat.answer_chat",
        unexpected_answer_chat,
    )

    response = client.post(
        "/api/v1/chat/",
        json={"question": "Hello"},
        headers=get_auth_headers(user),
    )

    assert response.status_code == 403
    assert response.json()["detail"] == (
        "You do not have permission to perform this action."
    )

    audit_log = (
        db_session.query(AuditLog)
        .filter(
            AuditLog.user_id == user.id,
            AuditLog.action.in_(
                ["chat.requested", "chat.completed", "chat.failed"]
            ),
        )
        .first()
    )

    assert audit_log is None


def test_chat_rejects_token_with_wrong_tenant(
    client,
    db_session,
    monkeypatch,
):
    """A JWT with a tenant claim different from the DB user is rejected."""

    user = create_test_user(
        db_session,
        email="wrong_tenant@example.com",
        tenant_id="tenant-correct",
    )

    wrong_tenant_token = create_access_token(
        subject=str(user.id),
        tenant_id="tenant-incorrect",
    )

    def unexpected_answer_chat(**kwargs):
        raise AssertionError("Chat service must not be called.")

    monkeypatch.setattr(
        "backend.api.v1.endpoints.chat.answer_chat",
        unexpected_answer_chat,
    )

    response = client.post(
        "/api/v1/chat/",
        json={"question": "Hello"},
        headers={
            "Authorization": f"Bearer {wrong_tenant_token}",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid authentication credentials."
    )


def test_chat_rejects_inactive_user(
    client,
    db_session,
    monkeypatch,
):
    """An inactive account cannot access the chat API."""

    user = create_test_user(
        db_session,
        email="inactive_user@example.com",
        tenant_id="tenant-api-3",
    )

    user.is_active = False
    db_session.commit()

    def unexpected_answer_chat(**kwargs):
        raise AssertionError("Chat service must not be called.")

    monkeypatch.setattr(
        "backend.api.v1.endpoints.chat.answer_chat",
        unexpected_answer_chat,
    )

    response = client.post(
        "/api/v1/chat/",
        json={"question": "Hello"},
        headers=get_auth_headers(user),
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid authentication credentials."
    )
