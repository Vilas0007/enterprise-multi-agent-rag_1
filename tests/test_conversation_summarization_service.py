
"""Tests for the persistent conversation summarization service."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.models.user import User
from backend.repositories.conversation_repository import (
    create_conversation,
    get_conversation_summary,
    save_message,
)
from backend.services.conversation_summarization_service import (
    ConversationSummarizationService,
)


TENANT_ID = "tenant-summary-service"


def create_test_conversation(db_session):
    user = User(
        email="summary-service@example.com",
        full_name="Summary Service User",
        hashed_password="test-password-hash",
        tenant_id=TENANT_ID,
    )

    db_session.add(user)
    db_session.flush()

    conversation = create_conversation(
        db_session,
        conversation_id="summary-service-conversation",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    return user, conversation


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


def make_service(summary_text="The user discussed leave policies."):
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(content=summary_text)

    return ConversationSummarizationService(llm=llm), llm


def test_summarize_creates_persistent_summary(db_session):
    user, conversation = create_test_conversation(db_session)
    messages = add_messages(db_session, user, conversation, 12)

    service, llm = make_service(
        "The user discussed company leave policies."
    )

    result = service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    saved_summary = get_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result["status"] == "summarized"
    assert result["messages_summarized"] == 2
    assert result["summarized_through_message_id"] == messages[1].id

    assert saved_summary is not None
    assert saved_summary.summary == (
        "The user discussed company leave policies."
    )

    llm.invoke.assert_called_once()


def test_summarize_skips_when_there_are_not_enough_old_messages(
    db_session,
):
    user, conversation = create_test_conversation(db_session)
    add_messages(db_session, user, conversation, 10)

    service, llm = make_service()

    result = service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result["status"] == "skipped"
    assert result["messages_summarized"] == 0
    llm.invoke.assert_not_called()


def test_summarize_skips_when_conversation_has_no_messages(db_session):
    user, conversation = create_test_conversation(db_session)

    service, llm = make_service()

    result = service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result["status"] == "skipped"
    llm.invoke.assert_not_called()


def test_summarize_includes_previous_summary_in_prompt(db_session):
    user, conversation = create_test_conversation(db_session)
    messages = add_messages(db_session, user, conversation, 16)

    service, llm = make_service("Updated conversation summary.")

    service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    first_cursor = messages[5].id

    from backend.repositories.conversation_repository import (
        save_conversation_summary,
    )

    # Replace the first summary with a known existing summary.
    save_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        summary="Previous summary about the user's project.",
        summarized_through_message_id=first_cursor,
    )

    # Add new messages so there are additional older messages.
    add_messages(db_session, user, conversation, 4)

    service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    human_prompt = llm.invoke.call_args.args[0][1].content

    assert "Previous summary about the user's project." in human_prompt
    assert "Conversation message" in human_prompt
    assert "not verified factual evidence" in (
        llm.invoke.call_args.args[0][0].content.lower()
    )


def test_summarize_does_not_repeat_already_summarized_messages(
    db_session,
):
    user, conversation = create_test_conversation(db_session)
    add_messages(db_session, user, conversation, 16)

    service, llm = make_service("First summary.")
    
    first_result = service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    first_call_prompt = llm.invoke.call_args.args[0][1].content

    # Add four new messages. The latest ten still remain outside
    # the summarization batch.
    add_messages(db_session, user, conversation, 4)

    llm.invoke.return_value = SimpleNamespace(content="Updated summary.")

    second_result = service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    second_call_prompt = llm.invoke.call_args.args[0][1].content

    assert first_result["messages_summarized"] == 6
    assert second_result["messages_summarized"] == 4

    # The second prompt includes the previous summary and only
    # the newly eligible messages.
    assert "First summary." in second_call_prompt
    assert "Conversation message 7" in second_call_prompt
    assert "Conversation message 16" not in second_call_prompt

    assert llm.invoke.call_count == 2
    assert "Conversation message 1" in first_call_prompt


def test_summarize_rejects_empty_llm_response(db_session):
    user, conversation = create_test_conversation(db_session)
    add_messages(db_session, user, conversation, 12)

    service, llm = make_service("")
    
    with pytest.raises(ValueError, match="empty conversation summary"):
        service.summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
        )

    llm.invoke.assert_called_once()

    assert get_conversation_summary(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    ) is None


def test_summarize_rejects_excessively_long_llm_response(db_session):
    user, conversation = create_test_conversation(db_session)
    add_messages(db_session, user, conversation, 12)

    service, llm = make_service("A" * 12001)

    with pytest.raises(ValueError, match="exceeds the allowed length"):
        service.summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
        )

    llm.invoke.assert_called_once()


def test_summarize_rejects_another_users_conversation(db_session):
    owner, conversation = create_test_conversation(db_session)

    other_user = User(
        email="another-summary-user@example.com",
        full_name="Another User",
        hashed_password="test-password-hash",
        tenant_id=TENANT_ID,
    )

    db_session.add(other_user)
    db_session.flush()

    add_messages(db_session, owner, conversation, 12)

    service, llm = make_service()

    with pytest.raises(ValueError, match="Conversation was not found"):
        service.summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=other_user.id,
            tenant_id=other_user.tenant_id,
        )

    llm.invoke.assert_not_called()


def test_summarize_rejects_different_tenant(db_session):
    user, conversation = create_test_conversation(db_session)
    add_messages(db_session, user, conversation, 12)

    service, llm = make_service()

    with pytest.raises(ValueError, match="Conversation was not found"):
        service.summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id="another-tenant",
        )

    llm.invoke.assert_not_called()


def test_summarize_rejects_invalid_user_id(db_session):
    user, conversation = create_test_conversation(db_session)

    service, llm = make_service()

    with pytest.raises(ValueError, match="valid user ID"):
        service.summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=True,
            tenant_id=user.tenant_id,
        )

    llm.invoke.assert_not_called()


def test_summarize_rejects_invalid_recent_message_limit(db_session):
    user, conversation = create_test_conversation(db_session)

    service, llm = make_service()

    with pytest.raises(ValueError, match="positive integer"):
        service.summarize(
            db_session,
            conversation_id=conversation.id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            keep_recent=0,
        )

    llm.invoke.assert_not_called()


def test_summarize_processes_at_most_one_hundred_messages(db_session):
    user, conversation = create_test_conversation(db_session)
    messages = add_messages(db_session, user, conversation, 120)

    service, llm = make_service("Batch summary.")

    result = service.summarize(
        db_session,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    assert result["messages_summarized"] == 100
    assert result["summarized_through_message_id"] == messages[99].id
    llm.invoke.assert_called_once()
