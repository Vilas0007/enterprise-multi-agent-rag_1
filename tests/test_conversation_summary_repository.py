
"""Tests for persistent conversation summary repository operations."""

import pytest

from backend.models.conversation_message import ConversationMessage
from backend.models.conversation_summary import ConversationSummary
from backend.models.user import User
from backend.repositories.conversation_repository import (
    create_conversation,
    get_conversation_summary,
    get_messages_to_summarize,
    save_message,
    save_conversation_summary,
)


def create_test_user(db_session, email="summary@example.com"):
    user = User(
        email=email,
        full_name="Summary Test User",
        hashed_password="test-password-hash",
        tenant_id="tenant-summary",
    )

    db_session.add(user)
    db_session.flush()

    return user


def create_test_conversation(db_session, user):
    return create_conversation(
        db_session,
        conversation_id="summary-conversation-123",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )


def add_messages(db_session, user, conversation, count):
    messages = []

    for index in range(count):
        message = save_message(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="user" if index % 2 == 0 else "assistant",
            content=f"Conversation message {index + 1}",
        )

        messages.append(message)

    return messages


def test_get_conversation_summary_returns_none_when_missing(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    result = get_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result is None


def test_save_and_get_conversation_summary(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 12)

    saved = save_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summary="The user discussed company leave policies.",
        summarized_through_message_id=messages[1].id,
    )

    result = get_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert saved.id is not None
    assert result is not None
    assert result.summary == "The user discussed company leave policies."
    assert result.summarized_through_message_id == messages[1].id


def test_save_summary_updates_existing_summary(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 12)

    save_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summary="First summary.",
        summarized_through_message_id=messages[1].id,
    )

    updated = save_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summary="Updated summary.",
        summarized_through_message_id=messages[3].id,
    )

    assert updated.summary == "Updated summary."
    assert updated.summarized_through_message_id == messages[3].id

    assert db_session.query(ConversationSummary).count() == 1


def test_get_messages_to_summarize_excludes_latest_ten(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 12)

    result = get_messages_to_summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        keep_recent=10,
    )

    assert [message.id for message in result] == [
        messages[0].id,
        messages[1].id,
    ]


def test_get_messages_to_summarize_uses_existing_cursor(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 16)

    result = get_messages_to_summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summarized_through_message_id=messages[1].id,
        keep_recent=10,
    )

    assert [message.id for message in result] == [
        messages[2].id,
        messages[3].id,
        messages[4].id,
        messages[5].id,
    ]


def test_get_messages_to_summarize_rejects_invalid_limit(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)

    with pytest.raises(ValueError, match="positive integer"):
        get_messages_to_summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            keep_recent=0,
        )


def test_get_summary_rejects_another_users_conversation(db_session):
    owner = create_test_user(db_session)
    other_user = create_test_user(
        db_session,
        email="other-summary@example.com",
    )

    conversation = create_test_conversation(db_session, owner)

    with pytest.raises(ValueError, match="Conversation was not found"):
        get_conversation_summary(
            db_session,
            conversation_id=conversation.id,
            user_id=other_user.id,
            tenant_id=owner.tenant_id,
        )


def test_save_summary_rejects_wrong_tenant(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 2)

    with pytest.raises(ValueError, match="Conversation was not found"):
        save_conversation_summary(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id="another-tenant",
            summary="Unauthorized summary.",
            summarized_through_message_id=messages[0].id,
        )


def test_save_summary_rejects_empty_summary(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 2)

    with pytest.raises(ValueError, match="cannot be empty"):
        save_conversation_summary(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            summary=" ",
            summarized_through_message_id=messages[0].id,
        )


def test_save_summary_rejects_cursor_from_another_conversation(db_session):
    user = create_test_user(db_session)
    first_conversation = create_test_conversation(db_session, user)

    other_conversation = create_conversation(
        db_session,
        conversation_id="another-conversation",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    messages = add_messages(db_session, user, first_conversation, 2)

    with pytest.raises(ValueError, match="cursor message was not found"):
        save_conversation_summary(
            db_session,
            conversation_id=other_conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            summary="Incorrect conversation summary.",
            summarized_through_message_id=messages[0].id,
        )


def test_save_summary_rejects_cursor_moving_backwards(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 12)

    save_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summary="First summary.",
        summarized_through_message_id=messages[5].id,
    )

    with pytest.raises(ValueError, match="cannot move backwards"):
        save_conversation_summary(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            summary="Older summary.",
            summarized_through_message_id=messages[2].id,
        )


def test_original_messages_are_preserved_after_summary(db_session):
    user = create_test_user(db_session)
    conversation = create_test_conversation(db_session, user)
    messages = add_messages(db_session, user, conversation, 12)

    save_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summary="Summary of older messages.",
        summarized_through_message_id=messages[1].id,
    )

    assert (
        db_session.query(ConversationMessage)
        .filter(
            ConversationMessage.conversation_id == conversation.id
        )
        .count()
        == 12
    )
