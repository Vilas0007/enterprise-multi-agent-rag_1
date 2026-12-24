
"""Tests for persistent conversation repository operations."""


from datetime import datetime, timedelta, timezone

import pytest


from backend.models.conversation_message import ConversationMessage
from backend.models.user import User
from backend.repositories.conversation_repository import (
    create_conversation,
    get_recent_messages,
    get_user_conversation,
    save_message,
    update_conversation_timestamp,
)


def create_test_user(
    db_session,
    *,
    email="test@example.com",
    tenant_id="tenant-123",
):
    """Create a user for conversation repository tests."""

    user = User(
        email=email,
        full_name="Test User",
        hashed_password="test-hashed-password",
        tenant_id=tenant_id,
    )

    db_session.add(user)
    db_session.flush()

    return user


def create_test_conversation(db_session, user):
    """Create a conversation for a test user."""

    return create_conversation(
        db_session,
        conversation_id="conversation-123",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )


def test_create_conversation(db_session):
    user = create_test_user(db_session)

    conversation = create_test_conversation(db_session, user)

    assert conversation.id == "conversation-123"
    assert conversation.user_id == user.id
    assert conversation.tenant_id == user.tenant_id
    assert conversation.created_at is not None
    assert conversation.updated_at is not None


def test_create_conversation_rejects_empty_id(db_session):
    user = create_test_user(db_session)

    with pytest.raises(ValueError, match="Conversation ID is required"):
        create_conversation(
            db_session,
            conversation_id=" ",
            user_id=user.id,
            tenant_id=user.tenant_id,
        )


def test_create_conversation_rejects_invalid_user_id(db_session):
    with pytest.raises(ValueError, match="valid user ID"):
        create_conversation(
            db_session,
            conversation_id="conversation-123",
            user_id=0,
            tenant_id="tenant-123",
        )


def test_get_user_conversation_returns_owned_conversation(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    result = get_user_conversation(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result is not None
    assert result.id == conversation.id


def test_get_user_conversation_rejects_different_user(db_session):
    owner = create_test_user(
        db_session,
        email="owner@example.com",
    )
    another_user = create_test_user(
        db_session,
        email="another@example.com",
    )

    conversation = create_test_conversation(db_session, owner)

    result = get_user_conversation(
        db_session,
        conversation_id=conversation.id,
        user_id=another_user.id,
        tenant_id=owner.tenant_id,
    )

    assert result is None


def test_get_user_conversation_rejects_different_tenant(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    result = get_user_conversation(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id="another-tenant",
    )

    assert result is None


def test_get_user_conversation_returns_none_for_unknown_id(db_session):
    user = create_test_user(db_session)

    result = get_user_conversation(
        db_session,
        conversation_id="unknown-conversation",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result is None


def test_save_message_persists_user_and_assistant_messages(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    user_message = save_message(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        role="user",
        content="What is the leave policy?",
    )

    assistant_message = save_message(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        role="assistant",
        content="Please refer to the company leave policy.",
    )

    assert user_message.id is not None
    assert user_message.role == "user"
    assert user_message.content == "What is the leave policy?"

    assert assistant_message.id is not None
    assert assistant_message.role == "assistant"
    assert assistant_message.content == (
        "Please refer to the company leave policy."
    )

    assert user_message.tenant_id == user.tenant_id
    assert assistant_message.tenant_id == user.tenant_id


def test_save_message_rejects_invalid_role(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    with pytest.raises(ValueError, match="Message role"):
        save_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="system",
            content="System message",
        )


def test_save_message_rejects_empty_content(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    with pytest.raises(ValueError, match="cannot be empty"):
        save_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="user",
            content="   ",
        )


def test_save_message_rejects_another_users_conversation(db_session):
    owner = create_test_user(
        db_session,
        email="owner@example.com",
    )
    another_user = create_test_user(
        db_session,
        email="another@example.com",
    )

    conversation = create_test_conversation(db_session, owner)

    with pytest.raises(ValueError, match="Conversation was not found"):
        save_message(
            db_session,
            conversation_id=conversation.id,
            user_id=another_user.id,
            tenant_id=owner.tenant_id,
            role="user",
            content="Unauthorized message",
        )

    assert db_session.query(ConversationMessage).count() == 0


def test_get_recent_messages_returns_chronological_order(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    contents = [
        "First question",
        "First answer",
        "Second question",
        "Second answer",
    ]

    for index, content in enumerate(contents):
        save_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="user" if index % 2 == 0 else "assistant",
            content=content,
        )

    messages = get_recent_messages(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        limit=10,
    )

    assert [message.content for message in messages] == contents


def test_get_recent_messages_respects_limit(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    for index in range(5):
        save_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="user",
            content=f"Message {index + 1}",
        )

    messages = get_recent_messages(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        limit=2,
    )

    assert len(messages) == 2
    assert [message.content for message in messages] == [
        "Message 4",
        "Message 5",
    ]


def test_get_recent_messages_rejects_invalid_limit(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    with pytest.raises(ValueError, match="positive integer"):
        get_recent_messages(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            limit=0,
        )


def test_get_recent_messages_rejects_another_users_conversation(db_session):
    owner = create_test_user(
        db_session,
        email="owner@example.com",
    )
    another_user = create_test_user(
        db_session,
        email="another@example.com",
    )

    conversation = create_test_conversation(db_session, owner)

    with pytest.raises(ValueError, match="Conversation was not found"):
        get_recent_messages(
            db_session,
            conversation_id=conversation.id,
            user_id=another_user.id,
            tenant_id=owner.tenant_id,
        )


def test_update_conversation_timestamp(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    old_timestamp = datetime.now(timezone.utc) - timedelta(days=1)
    conversation.updated_at = old_timestamp
    db_session.flush()

    update_conversation_timestamp(db_session, conversation)

    assert conversation.updated_at > old_timestamp
