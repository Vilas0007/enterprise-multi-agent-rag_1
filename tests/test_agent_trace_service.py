
"""Tests for agent execution tracing repository and service operations."""

from datetime import datetime, timedelta, timezone

import pytest

from backend.models.agent_execution_trace import (
    AgentExecutionTrace,
    AgentTraceEvent,
)
from backend.models.user import User
from backend.repositories.agent_trace_repository import (
    calculate_duration_ms,
)
from backend.services.agent_trace_service import (
    fetch_execution_trace,
    finish_execution_trace,
    finish_node_event,
    start_execution_trace,
    start_node_event,
)


def create_test_user(
    db_session,
    *,
    email="trace-user@example.com",
    tenant_id="tenant-123",
):
    """Create a user for agent tracing tests."""

    user = User(
        email=email,
        full_name="Trace Test User",
        hashed_password="test-hashed-password",
        tenant_id=tenant_id,
    )

    db_session.add(user)
    db_session.flush()

    return user


def create_test_trace(db_session, user):
    """Create a conversation and start an execution trace."""

    from backend.repositories.conversation_repository import (
        create_conversation,
    )

    conversation = create_conversation(
        db_session,
        conversation_id=f"conversation-{user.id}",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    trace = start_execution_trace(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    return conversation, trace


def test_start_execution_trace(db_session):
    user = create_test_user(db_session)

    conversation, trace = create_test_trace(db_session, user)

    assert trace.trace_id is not None
    assert len(trace.trace_id) == 36
    assert trace.conversation_id == conversation.id
    assert trace.user_id == user.id
    assert trace.tenant_id == user.tenant_id
    assert trace.execution_status == "running"
    assert trace.started_at is not None
    assert trace.completed_at is None
    assert trace.duration_ms is None


def test_start_execution_trace_generates_unique_ids(db_session):
    user = create_test_user(db_session)

    first_conversation, first_trace = create_test_trace(
        db_session,
        user,
    )

    from backend.repositories.conversation_repository import (
        create_conversation,
    )

    second_conversation = create_conversation(
        db_session,
        conversation_id="second-conversation",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    second_trace = start_execution_trace(
        db_session,
        conversation_id=second_conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert first_conversation.id != second_conversation.id
    assert first_trace.trace_id != second_trace.trace_id


def test_start_execution_trace_rejects_another_users_conversation(
    db_session,
):
    owner = create_test_user(
        db_session,
        email="owner@example.com",
    )

    another_user = create_test_user(
        db_session,
        email="another@example.com",
    )

    from backend.repositories.conversation_repository import (
        create_conversation,
    )

    conversation = create_conversation(
        db_session,
        conversation_id="owner-conversation",
        user_id=owner.id,
        tenant_id=owner.tenant_id,
    )

    with pytest.raises(ValueError, match="Conversation was not found"):
        start_execution_trace(
            db_session,
            conversation_id=conversation.id,
            user_id=another_user.id,
            tenant_id=owner.tenant_id,
        )


def test_start_execution_trace_rejects_wrong_tenant(db_session):
    user = create_test_user(db_session)

    from backend.repositories.conversation_repository import (
        create_conversation,
    )

    conversation = create_conversation(
        db_session,
        conversation_id="tenant-conversation",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    with pytest.raises(ValueError, match="Conversation was not found"):
        start_execution_trace(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id="another-tenant",
        )


def test_start_node_event(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    assert event.id is not None
    assert event.trace_id == trace.trace_id
    assert event.node_name == "retrieval"
    assert event.event_status == "running"
    assert event.attempt_number == 1
    assert event.started_at is not None
    assert event.completed_at is None


def test_repeated_node_events_increment_attempt_number(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    first_event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    second_event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    third_event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="answer_generation",
    )

    assert first_event.attempt_number == 1
    assert second_event.attempt_number == 2
    assert third_event.attempt_number == 1


def test_start_node_event_rejects_wrong_tenant(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    with pytest.raises(ValueError, match="Execution trace was not found"):
        start_node_event(
            db_session,
            trace_id=trace.trace_id,
            tenant_id="another-tenant",
            node_name="retrieval",
        )


def test_finish_node_event_successfully(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    event.started_at = datetime.now(timezone.utc) - timedelta(seconds=2)
    db_session.flush()

    completed_event = finish_node_event(
        db_session,
        event_id=event.id,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        success=True,
    )

    assert completed_event.event_status == "completed"
    assert completed_event.completed_at is not None
    assert completed_event.duration_ms >= 1000
    assert completed_event.error_type is None


def test_finish_node_event_with_failure(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    completed_event = finish_node_event(
        db_session,
        event_id=event.id,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        success=False,
        error=RuntimeError("Retrieval failed"),
    )

    assert completed_event.event_status == "failed"
    assert completed_event.error_type == "RuntimeError"
    assert completed_event.completed_at is not None
    assert completed_event.duration_ms >= 0


def test_finish_node_event_rejects_invalid_event_id(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    with pytest.raises(ValueError, match="valid event ID"):
        finish_node_event(
            db_session,
            event_id=0,
            trace_id=trace.trace_id,
            tenant_id=user.tenant_id,
            success=True,
        )


def test_finish_node_event_cannot_complete_twice(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    finish_node_event(
        db_session,
        event_id=event.id,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        success=True,
    )

    with pytest.raises(ValueError, match="already been completed"):
        finish_node_event(
            db_session,
            event_id=event.id,
            trace_id=trace.trace_id,
            tenant_id=user.tenant_id,
            success=True,
        )


def test_finish_execution_trace_successfully(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    trace.started_at = datetime.now(timezone.utc) - timedelta(seconds=3)
    db_session.flush()

    completed_trace = finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        success=True,
        selected_agent="retrieval",
        retry_count=1,
    )

    assert completed_trace.execution_status == "completed"
    assert completed_trace.selected_agent == "retrieval"
    assert completed_trace.retry_count == 1
    assert completed_trace.completed_at is not None
    assert completed_trace.duration_ms >= 2000
    assert completed_trace.error_type is None


def test_finish_execution_trace_with_failure(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    completed_trace = finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        success=False,
        error=RuntimeError("Workflow failed"),
    )

    assert completed_trace.execution_status == "failed"
    assert completed_trace.error_type == "RuntimeError"
    assert completed_trace.completed_at is not None
    assert completed_trace.duration_ms >= 0


def test_finish_execution_trace_rejects_wrong_user(db_session):
    owner = create_test_user(
        db_session,
        email="trace-owner@example.com",
    )

    another_user = create_test_user(
        db_session,
        email="trace-another@example.com",
    )

    _, trace = create_test_trace(db_session, owner)

    with pytest.raises(ValueError, match="Execution trace was not found"):
        finish_execution_trace(
            db_session,
            trace_id=trace.trace_id,
            user_id=another_user.id,
            tenant_id=owner.tenant_id,
            success=True,
        )


def test_finish_execution_trace_rejects_negative_retry_count(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    with pytest.raises(ValueError, match="cannot be negative"):
        finish_execution_trace(
            db_session,
            trace_id=trace.trace_id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            success=True,
            retry_count=-1,
        )


def test_execution_trace_cannot_be_completed_twice(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        success=True,
    )

    with pytest.raises(ValueError, match="already been completed"):
        finish_execution_trace(
            db_session,
            trace_id=trace.trace_id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            success=True,
        )


def test_cannot_add_event_to_completed_trace(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        success=True,
    )

    with pytest.raises(ValueError, match="completed trace"):
        start_node_event(
            db_session,
            trace_id=trace.trace_id,
            tenant_id=user.tenant_id,
            node_name="retrieval",
        )


def test_fetch_execution_trace_returns_owned_trace(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    result = fetch_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result is not None
    assert result.trace_id == trace.trace_id
    assert result.user_id == user.id


def test_fetch_execution_trace_rejects_another_user(db_session):
    owner = create_test_user(
        db_session,
        email="fetch-owner@example.com",
    )

    another_user = create_test_user(
        db_session,
        email="fetch-another@example.com",
    )

    _, trace = create_test_trace(db_session, owner)

    result = fetch_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=another_user.id,
        tenant_id=owner.tenant_id,
    )

    assert result is None


def test_fetch_execution_trace_rejects_another_tenant(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    result = fetch_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id="another-tenant",
    )

    assert result is None


def test_fetch_execution_trace_returns_none_for_unknown_id(db_session):
    user = create_test_user(db_session)

    result = fetch_execution_trace(
        db_session,
        trace_id="unknown-trace",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result is None


def test_trace_events_are_accessible_from_trace_relationship(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    first_event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="retrieval",
    )

    second_event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="answer_generation",
    )

    db_session.flush()

    assert len(trace.events) == 2
    assert first_event in trace.events
    assert second_event in trace.events


def test_calculate_duration_ms_handles_timezone_naive_values():
    started_at = datetime(2026, 12, 15, 10, 0, 0)
    completed_at = datetime(2026, 12, 15, 10, 0, 2)

    duration = calculate_duration_ms(
        started_at,
        completed_at,
    )

    assert duration == 2000


def test_calculate_duration_ms_handles_timezone_aware_values():
    started_at = datetime(
        2026, 12, 15, 10, 0, 0,
        tzinfo=timezone.utc,
    )
    completed_at = datetime(
        2026, 12, 15, 10, 0, 5,
        tzinfo=timezone.utc,
    )

    duration = calculate_duration_ms(
        started_at,
        completed_at,
    )

    assert duration == 5000


def test_trace_models_are_persisted_in_database(db_session):
    user = create_test_user(db_session)
    _, trace = create_test_trace(db_session, user)

    event = start_node_event(
        db_session,
        trace_id=trace.trace_id,
        tenant_id=user.tenant_id,
        node_name="supervisor",
    )

    db_session.commit()

    stored_trace = db_session.get(
        AgentExecutionTrace,
        trace.trace_id,
    )
    stored_event = db_session.get(
        AgentTraceEvent,
        event.id,
    )

    assert stored_trace is not None
    assert stored_event is not None
    assert stored_event.trace_id == stored_trace.trace_id
