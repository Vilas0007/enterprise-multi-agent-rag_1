
"""End-to-end tests for persistent agent conversation memory.

These tests exercise:
1. Authenticated API requests.
2. Real conversation and message database persistence.
3. Memory across multiple API requests.
4. Conversation ownership and tenant isolation.
5. The 10-message history limit.
6. Persistence behavior when workflow execution fails.
7. Rolling conversation summary persistence and cursor advancement.
8. Summarization failure and recovery.

External AI services are mocked to avoid API calls and charges.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.models.conversation import Conversation
from backend.models.conversation_message import ConversationMessage
from backend.models.conversation_summary import ConversationSummary
from backend.models.user import Role, User
from backend.security.jwt_handler import create_access_token
from backend.services.conversation_summarization_service import (
    ConversationSummarizationService,
)


def create_test_user(
    db_session,
    *,
    email: str,
    tenant_id: str,
) -> User:
    """Create an authenticated user with the normal user role."""

    role = (
        db_session.query(Role)
        .filter(Role.name == "user")
        .first()
    )

    user = User(
        email=email,
        full_name="Memory E2E Test User",
        hashed_password="test-password-hash",
        tenant_id=tenant_id,
        is_active=True,
        roles=[role],
    )

    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)

    return user


def get_auth_headers(user: User) -> dict[str, str]:
    """Create JWT authorization headers."""

    token = create_access_token(
        subject=str(user.id),
        tenant_id=user.tenant_id,
    )

    return {"Authorization": f"Bearer {token}"}


def create_fake_workflow(
    *,
    calls: list | None = None,
    fail: bool = False,
):
    """Create a mocked workflow that captures its input."""

    captured_calls = calls if calls is not None else []

    workflow = Mock()

    def fake_invoke(state):
        # Copy the input so later changes cannot affect assertions.
        captured_calls.append(
            {
                "question": state["question"],
                "tenant_id": state["tenant_id"],
                "permissions": list(state["permissions"]),
                "conversation_history": [
                    dict(message)
                    for message in state["conversation_history"]
                ],
                "conversation_summary": state.get(
                    "conversation_summary",
                    "",
                ),
            }
        )

        if fail:
            raise RuntimeError("Simulated workflow failure")

        return {
            "agent_output": {
                "status": "answered",
                "message": f"Answer to: {state['question']}",
                "citations": [],
            }
        }

    workflow.invoke.side_effect = fake_invoke

    return workflow


def configure_fake_ai_services(monkeypatch, workflow):
    """Replace external AI dependencies with test doubles."""

    monkeypatch.setattr(
        "backend.services.chat_service.get_advanced_retrieval_pipeline",
        lambda: Mock(),
    )

    monkeypatch.setattr(
        "backend.services.chat_service.get_retrieval_evaluation_service",
        lambda: Mock(),
    )

    monkeypatch.setattr(
        "backend.services.chat_service.get_answer_generation_service",
        lambda: Mock(),
    )

    monkeypatch.setattr(
        "backend.services.chat_service.build_agent_workflow",
        lambda **kwargs: workflow,
    )

    # Mock only the external LLM.
    # The actual summarization service and database repository
    # execute during E2E tests.
    fake_llm = Mock()

    fake_llm.invoke.return_value = SimpleNamespace(
        content=(
            "The conversation discusses company policies, "
            "employee questions, and follow-up information."
        )
    )

    monkeypatch.setattr(
        "backend.services.chat_service.get_conversation_summarization_service",
        lambda: ConversationSummarizationService(llm=fake_llm),
    )

    return fake_llm


def get_conversation_messages(db_session, conversation_id):
    """Return persisted messages in chronological order."""

    return (
        db_session.query(ConversationMessage)
        .filter(
            ConversationMessage.conversation_id == conversation_id
        )
        .order_by(
            ConversationMessage.created_at,
            ConversationMessage.id,
        )
        .all()
    )


def test_memory_persists_across_two_authenticated_api_requests(
    client,
    db_session,
    monkeypatch,
):
    """The second API request must receive the first request's memory."""

    user = create_test_user(
        db_session,
        email="memory_two_requests@example.com",
        tenant_id="tenant-memory-1",
    )

    workflow_calls = []
    workflow = create_fake_workflow(calls=workflow_calls)

    configure_fake_ai_services(monkeypatch, workflow)

    # Request 1: Start a new conversation.
    first_response = client.post(
        "/api/v1/chat/",
        json={
            "question": "What is the company leave policy?",
        },
        headers=get_auth_headers(user),
    )

    assert first_response.status_code == 200

    first_data = first_response.json()
    conversation_id = first_data["conversation_id"]

    assert conversation_id
    assert first_data["status"] == "answered"
    assert workflow_calls[0]["conversation_history"] == []

    # Request 2: Continue the same conversation.
    second_response = client.post(
        "/api/v1/chat/",
        json={
            "question": "How many days are allowed?",
            "conversation_id": conversation_id,
        },
        headers=get_auth_headers(user),
    )

    assert second_response.status_code == 200

    second_data = second_response.json()

    assert second_data["conversation_id"] == conversation_id
    assert second_data["status"] == "answered"

    assert workflow_calls[1]["conversation_history"] == [
        {
            "role": "user",
            "content": "What is the company leave policy?",
        },
        {
            "role": "assistant",
            "content": (
                "Answer to: What is the company leave policy?"
            ),
        },
    ]

    # Refresh objects because API requests use separate DB sessions.
    db_session.expire_all()

    conversation = (
        db_session.query(Conversation)
        .filter(Conversation.id == conversation_id)
        .first()
    )

    assert conversation is not None
    assert conversation.user_id == user.id
    assert conversation.tenant_id == user.tenant_id

    messages = get_conversation_messages(
        db_session,
        conversation_id,
    )

    assert len(messages) == 4

    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    assert messages[0].content == (
        "What is the company leave policy?"
    )

    assert messages[1].content == (
        "Answer to: What is the company leave policy?"
    )

    assert messages[2].content == (
        "How many days are allowed?"
    )

    assert messages[3].content == (
        "Answer to: How many days are allowed?"
    )

    assert workflow.invoke.call_count == 2


def test_memory_history_is_limited_to_latest_ten_messages(
    client,
    db_session,
    monkeypatch,
):
    """Only the latest ten messages should enter the workflow."""

    user = create_test_user(
        db_session,
        email="memory_limit@example.com",
        tenant_id="tenant-memory-2",
    )

    workflow_calls = []
    workflow = create_fake_workflow(calls=workflow_calls)

    configure_fake_ai_services(monkeypatch, workflow)

    conversation_id = None

    # Create six question-answer pairs: twelve messages.
    for number in range(1, 7):
        request_data = {
            "question": f"Question {number}",
        }

        if conversation_id:
            request_data["conversation_id"] = conversation_id

        response = client.post(
            "/api/v1/chat/",
            json=request_data,
            headers=get_auth_headers(user),
        )

        assert response.status_code == 200
        assert response.json()["status"] == "answered"

        conversation_id = response.json()["conversation_id"]

    db_session.expire_all()

    assert len(
        get_conversation_messages(
            db_session,
            conversation_id,
        )
    ) == 12

    # Seventh request should receive only the latest ten messages.
    response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Question 7",
            "conversation_id": conversation_id,
        },
        headers=get_auth_headers(user),
    )

    assert response.status_code == 200

    seventh_history = workflow_calls[6]["conversation_history"]

    assert len(seventh_history) == 10

    assert seventh_history[0] == {
        "role": "user",
        "content": "Question 2",
    }

    assert seventh_history[1] == {
        "role": "assistant",
        "content": "Answer to: Question 2",
    }

    assert seventh_history[-2] == {
        "role": "user",
        "content": "Question 6",
    }

    assert seventh_history[-1] == {
        "role": "assistant",
        "content": "Answer to: Question 6",
    }


@pytest.mark.parametrize(
    "other_tenant_id",
    [
        "tenant-memory-3",
        "tenant-different",
    ],
)
def test_memory_rejects_another_user_or_tenant(
    client,
    db_session,
    monkeypatch,
    other_tenant_id,
):
    """A different user or tenant cannot access another conversation."""

    owner = create_test_user(
        db_session,
        email="memory_owner@example.com",
        tenant_id="tenant-memory-3",
    )

    workflow_calls = []
    workflow = create_fake_workflow(calls=workflow_calls)

    configure_fake_ai_services(monkeypatch, workflow)

    # Owner creates a conversation.
    owner_response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Save my private conversation.",
        },
        headers=get_auth_headers(owner),
    )

    assert owner_response.status_code == 200

    conversation_id = owner_response.json()["conversation_id"]

    db_session.expire_all()

    original_messages = get_conversation_messages(
        db_session,
        conversation_id,
    )

    original_message_count = len(original_messages)

    # Another user, possibly in another tenant, attempts access.
    other_user = create_test_user(
        db_session,
        email=f"unauthorized_{other_tenant_id}@example.com",
        tenant_id=other_tenant_id,
    )

    unauthorized_response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Show me the private conversation.",
            "conversation_id": conversation_id,
        },
        headers=get_auth_headers(other_user),
    )

    assert unauthorized_response.status_code == 200
    assert unauthorized_response.json()["status"] == "error"

    # Unauthorized access must not invoke the agent workflow.
    assert workflow.invoke.call_count == 1

    # Unauthorized access must not add messages.
    db_session.expire_all()

    current_messages = get_conversation_messages(
        db_session,
        conversation_id,
    )

    assert len(current_messages) == original_message_count

    conversation = (
        db_session.query(Conversation)
        .filter(Conversation.id == conversation_id)
        .first()
    )

    assert conversation.user_id == owner.id
    assert conversation.tenant_id == owner.tenant_id


def test_user_message_remains_saved_when_workflow_fails(
    client,
    db_session,
    monkeypatch,
):
    """A failed workflow must not erase the committed user message."""

    user = create_test_user(
        db_session,
        email="memory_failure@example.com",
        tenant_id="tenant-memory-4",
    )

    workflow = create_fake_workflow(fail=True)

    configure_fake_ai_services(monkeypatch, workflow)

    response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Find the company security policy.",
        },
        headers=get_auth_headers(user),
    )

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["status"] == "error"

    conversation_id = response_data["conversation_id"]

    db_session.expire_all()

    conversation = (
        db_session.query(Conversation)
        .filter(Conversation.id == conversation_id)
        .first()
    )

    assert conversation is not None

    messages = get_conversation_messages(
        db_session,
        conversation_id,
    )

    assert len(messages) == 1
    assert messages[0].role == "user"

    assert messages[0].content == (
        "Find the company security policy."
    )

    assert not any(
        message.role == "assistant"
        for message in messages
    )

    workflow.invoke.assert_called_once()


def test_rolling_summary_persists_and_advances_cursor(
    client,
    db_session,
    monkeypatch,
):
    """Verify rolling summary generation through authenticated API calls."""

    user = create_test_user(
        db_session,
        email="memory_summary_e2e@example.com",
        tenant_id="tenant-memory-summary",
    )

    workflow_calls = []
    workflow = create_fake_workflow(calls=workflow_calls)

    fake_llm = configure_fake_ai_services(
        monkeypatch,
        workflow,
    )

    conversation_id = None

    # Send seven questions and receive seven assistant responses.
    for number in range(1, 8):
        request_data = {
            "question": f"Company policy question {number}",
        }

        if conversation_id:
            request_data["conversation_id"] = conversation_id

        response = client.post(
            "/api/v1/chat/",
            json=request_data,
            headers=get_auth_headers(user),
        )

        assert response.status_code == 200
        assert response.json()["status"] == "answered"

        conversation_id = response.json()["conversation_id"]

    # Refresh objects updated by the API sessions.
    db_session.expire_all()

    # Verify summary persistence.
    summary = (
        db_session.query(ConversationSummary)
        .filter(
            ConversationSummary.conversation_id == conversation_id
        )
        .first()
    )

    assert summary is not None

    assert summary.summary == (
        "The conversation discusses company policies, "
        "employee questions, and follow-up information."
    )

    # Verify original messages were preserved.
    messages = get_conversation_messages(
        db_session,
        conversation_id,
    )

    assert len(messages) == 14

    # Verify the summary cursor advanced.
    assert summary.summarized_through_message_id == messages[2].id

    # Verify the summary reached the agent workflow.
    assert workflow_calls[5]["conversation_summary"] != ""
    assert workflow_calls[6]["conversation_summary"] != ""

    # The seventh request should receive the latest ten
    # messages from before that request.
    assert len(workflow_calls[6]["conversation_history"]) == 10

    assert workflow_calls[6]["conversation_history"][0] == {
        "role": "user",
        "content": "Company policy question 2",
    }

    # Two rolling summary generations should have occurred.
    assert fake_llm.invoke.call_count == 2


def test_summarization_failure_preserves_previous_summary_and_recovers(
    client,
    db_session,
    monkeypatch,
):
    """A failed summary must preserve memory and allow a later retry."""

    user = create_test_user(
        db_session,
        email="memory_recovery@example.com",
        tenant_id="tenant-memory-recovery",
    )

    workflow_calls = []
    workflow = create_fake_workflow(calls=workflow_calls)

    # ---------------------------------------------------------
    # 1. Configure a working summarization LLM.
    # ---------------------------------------------------------

    initial_llm = configure_fake_ai_services(
        monkeypatch,
        workflow,
    )

    conversation_id = None

    # Create six question-answer pairs.
    # The sixth request generates the first summary.
    for number in range(1, 7):
        request_data = {
            "question": f"Recovery test question {number}",
        }

        if conversation_id:
            request_data["conversation_id"] = conversation_id

        response = client.post(
            "/api/v1/chat/",
            json=request_data,
            headers=get_auth_headers(user),
        )

        assert response.status_code == 200
        assert response.json()["status"] == "answered"

        conversation_id = response.json()["conversation_id"]

    # Refresh before reading data written by API sessions.
    db_session.expire_all()

    # Verify the initial summary exists.
    initial_summary = (
        db_session.query(ConversationSummary)
        .filter(
            ConversationSummary.conversation_id == conversation_id
        )
        .first()
    )

    assert initial_summary is not None

    previous_summary_text = initial_summary.summary
    previous_cursor = initial_summary.summarized_through_message_id

    assert previous_summary_text
    assert previous_cursor is not None
    assert initial_llm.invoke.call_count == 1

    # ---------------------------------------------------------
    # 2. Configure an LLM that simulates a summarization failure.
    # ---------------------------------------------------------

    failing_llm = Mock()

    failing_llm.invoke.side_effect = RuntimeError(
        "Simulated temporary LLM failure"
    )

    monkeypatch.setattr(
        "backend.services.chat_service.get_conversation_summarization_service",
        lambda: ConversationSummarizationService(llm=failing_llm),
    )

    # ---------------------------------------------------------
    # 3. Send the seventh request.
    # ---------------------------------------------------------

    failed_summary_response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Recovery test question 7",
            "conversation_id": conversation_id,
        },
        headers=get_auth_headers(user),
    )

    # Summarization failure must not fail the entire chat request.
    assert failed_summary_response.status_code == 200
    assert failed_summary_response.json()["status"] == "answered"

    assert failing_llm.invoke.call_count == 1

    # The workflow must still execute.
    assert workflow.invoke.call_count == 7

    # The workflow must receive the previous valid summary.
    assert workflow_calls[6]["conversation_summary"] == (
        previous_summary_text
    )

    # ---------------------------------------------------------
    # 4. Verify the previous summary was not damaged.
    # ---------------------------------------------------------

    # API requests use separate DB sessions. Expire cached objects
    # before verifying the database state.
    db_session.expire_all()

    summary_after_failure = (
        db_session.query(ConversationSummary)
        .filter(
            ConversationSummary.conversation_id == conversation_id
        )
        .first()
    )

    assert summary_after_failure is not None

    assert summary_after_failure.summary == previous_summary_text

    assert (
        summary_after_failure.summarized_through_message_id
        == previous_cursor
    )

    # ---------------------------------------------------------
    # 5. Verify messages were preserved after the failure.
    # ---------------------------------------------------------

    db_session.expire_all()

    messages_after_failure = get_conversation_messages(
        db_session,
        conversation_id,
    )

    # Six question-answer pairs plus the seventh question and answer.
    assert len(messages_after_failure) == 14

    assert messages_after_failure[-2].role == "user"
    assert messages_after_failure[-2].content == (
        "Recovery test question 7"
    )

    assert messages_after_failure[-1].role == "assistant"
    assert messages_after_failure[-1].content == (
        "Answer to: Recovery test question 7"
    )

    # ---------------------------------------------------------
    # 6. Restore a working summarization LLM.
    # ---------------------------------------------------------

    recovery_llm = Mock()

    recovery_llm.invoke.return_value = SimpleNamespace(
        content=(
            "Recovered summary containing the previous conversation "
            "context and the newly summarized messages."
        )
    )

    monkeypatch.setattr(
        "backend.services.chat_service.get_conversation_summarization_service",
        lambda: ConversationSummarizationService(llm=recovery_llm),
    )

    # ---------------------------------------------------------
    # 7. Send the eighth request to retry summarization.
    # ---------------------------------------------------------

    recovery_response = client.post(
        "/api/v1/chat/",
        json={
            "question": "Recovery test question 8",
            "conversation_id": conversation_id,
        },
        headers=get_auth_headers(user),
    )

    assert recovery_response.status_code == 200
    assert recovery_response.json()["status"] == "answered"

    assert recovery_llm.invoke.call_count == 1

    # The workflow must execute again.
    assert workflow.invoke.call_count == 8

    # The eighth request should receive the newly generated summary.
    assert workflow_calls[7]["conversation_summary"] == (
        "Recovered summary containing the previous conversation "
        "context and the newly summarized messages."
    )

    # ---------------------------------------------------------
    # 8. Verify successful summary recovery.
    # ---------------------------------------------------------

    # Refresh the test session before checking the recovered summary.
    db_session.expire_all()

    recovered_summary = (
        db_session.query(ConversationSummary)
        .filter(
            ConversationSummary.conversation_id == conversation_id
        )
        .first()
    )

    assert recovered_summary is not None

    assert recovered_summary.summary == (
        "Recovered summary containing the previous conversation "
        "context and the newly summarized messages."
    )

    # The cursor must advance after successful summarization.
    db_session.expire_all()

    messages_after_recovery = get_conversation_messages(
        db_session,
        conversation_id,
    )

    assert len(messages_after_recovery) == 16

    assert (
        recovered_summary.summarized_through_message_id
        == messages_after_recovery[4].id
    )

    # Original messages must remain preserved.
    assert messages_after_recovery[0].content == (
        "Recovery test question 1"
    )

    assert messages_after_recovery[-2].content == (
        "Recovery test question 8"
    )

    assert messages_after_recovery[-1].content == (
        "Answer to: Recovery test question 8"
    )
