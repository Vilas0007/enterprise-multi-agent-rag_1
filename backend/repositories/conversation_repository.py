"""Database operations for persistent conversation memory."""

from datetime import datetime, timezone
from backend.models.conversation_summary import ConversationSummary
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.conversation import Conversation
from backend.models.conversation_message import ConversationMessage


def create_conversation(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
) -> Conversation:
    """Create a conversation owned by one user and tenant."""

    if not conversation_id or not conversation_id.strip():
        raise ValueError("Conversation ID is required.")

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("A valid user ID is required.")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    conversation = Conversation(
        id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )

    db.add(conversation)
    db.flush()

    return conversation


def get_user_conversation(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
) -> Conversation | None:
    """
    Find a conversation belonging to the specified user and tenant.

    Returns None for missing conversations or conversations owned
    by another user or tenant.
    """

    if not conversation_id or not conversation_id.strip():
        raise ValueError("Conversation ID is required.")

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("A valid user ID is required.")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    statement = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user_id,
        Conversation.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def update_conversation_timestamp(
    db: Session,
    conversation: Conversation,
) -> None:
    """Update the conversation's last activity timestamp."""

    conversation.updated_at = datetime.now(timezone.utc)

    db.flush()


def save_message(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
    role: str,
    content: str,
) -> ConversationMessage:
    """
    Save one message after verifying conversation ownership.

    Only user and assistant messages are accepted.
    """

    if role not in {"user", "assistant"}:
        raise ValueError("Message role must be user or assistant.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")

    conversation = get_user_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )

    if conversation is None:
        raise ValueError("Conversation was not found.")

    message = ConversationMessage(
        conversation_id=conversation_id,
        tenant_id=tenant_id,
        role=role,
        content=content.strip(),
    )

    db.add(message)

    update_conversation_timestamp(db, conversation)

    db.flush()

    return message


def get_recent_messages(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
    limit: int = 10,
) -> list[ConversationMessage]:
    """
    Retrieve the latest messages for an authorized conversation.

    The database query retrieves newest messages first for efficiency.
    The returned list is reversed into chronological order so the
    language model receives the conversation in its natural sequence.
    """

    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("Message limit must be a positive integer.")

    conversation = get_user_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )

    if conversation is None:
        raise ValueError("Conversation was not found.")

    statement = (
        select(ConversationMessage)
        .where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.tenant_id == tenant_id,
        )
        .order_by(
            ConversationMessage.created_at.desc(),
            ConversationMessage.id.desc(),
        )
        .limit(limit)
    )

    recent_messages = list(db.scalars(statement).all())

    return list(reversed(recent_messages))


def get_conversation_summary(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
) -> ConversationSummary | None:
    """Get the summary only if the user owns the conversation."""

    conversation = get_user_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )

    if conversation is None:
        raise ValueError("Conversation was not found.")

    statement = select(ConversationSummary).where(
        ConversationSummary.conversation_id == conversation_id,
        ConversationSummary.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def get_messages_to_summarize(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
    summarized_through_message_id: int | None = None,
    keep_recent: int = 10,
) -> list[ConversationMessage]:
    """
    Retrieve unsummarized older messages.

    The latest keep_recent messages are excluded because they
    will be sent separately as recent conversation history.
    """

    if (
        not isinstance(keep_recent, int)
        or isinstance(keep_recent, bool)
        or keep_recent <= 0
    ):
        raise ValueError("Recent message limit must be a positive integer.")

    if summarized_through_message_id is not None:
        if (
            not isinstance(summarized_through_message_id, int)
            or isinstance(summarized_through_message_id, bool)
            or summarized_through_message_id <= 0
        ):
            raise ValueError("Invalid summarized message ID.")

    conversation = get_user_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )

    if conversation is None:
        raise ValueError("Conversation was not found.")

    # Find IDs of the latest messages that must remain as recent history.
    recent_ids_statement = (
        select(ConversationMessage.id)
        .where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.tenant_id == tenant_id,
        )
        .order_by(
            ConversationMessage.id.desc(),
        )
        .limit(keep_recent)
    )

    # Retrieve older messages not already included in the summary.
    statement = (
        select(ConversationMessage)
        .where(
            ConversationMessage.conversation_id == conversation_id,
            ConversationMessage.tenant_id == tenant_id,
            ConversationMessage.id.not_in(recent_ids_statement),
        )
        .order_by(ConversationMessage.id.asc())
    )

    if summarized_through_message_id is not None:
        statement = statement.where(
            ConversationMessage.id > summarized_through_message_id,
        )

    return list(db.scalars(statement).all())


def save_conversation_summary(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
    summary: str,
    summarized_through_message_id: int,
) -> ConversationSummary:
    """
    Create or update the rolling summary of an owned conversation.

    Original conversation messages are never modified or deleted.
    """

    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Conversation summary cannot be empty.")

    if len(summary.strip()) > 12000:
        raise ValueError("Conversation summary exceeds the allowed length.")

    if (
        not isinstance(summarized_through_message_id, int)
        or isinstance(summarized_through_message_id, bool)
        or summarized_through_message_id <= 0
    ):
        raise ValueError("Invalid summarized message ID.")

    conversation = get_user_conversation(
        db,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )

    if conversation is None:
        raise ValueError("Conversation was not found.")

    # Verify that the cursor belongs to this exact conversation.
    message_statement = select(ConversationMessage).where(
        ConversationMessage.id == summarized_through_message_id,
        ConversationMessage.conversation_id == conversation_id,
        ConversationMessage.tenant_id == tenant_id,
    )

    cursor_message = db.scalar(message_statement)

    if cursor_message is None:
        raise ValueError("Summary cursor message was not found.")

    summary_statement = select(ConversationSummary).where(
        ConversationSummary.conversation_id == conversation_id,
        ConversationSummary.tenant_id == tenant_id,
    )

    existing_summary = db.scalar(summary_statement)

    if existing_summary is not None:
        if (
            summarized_through_message_id
            < existing_summary.summarized_through_message_id
        ):
            raise ValueError("Summary cursor cannot move backwards.")

        existing_summary.summary = summary.strip()
        existing_summary.summarized_through_message_id = (
            summarized_through_message_id
        )

        db.flush()

        return existing_summary

    new_summary = ConversationSummary(
        conversation_id=conversation_id,
        tenant_id=tenant_id,
        summary=summary.strip(),
        summarized_through_message_id=summarized_through_message_id,
    )

    db.add(new_summary)
    db.flush()

    return new_summary
