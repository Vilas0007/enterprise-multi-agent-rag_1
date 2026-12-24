
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.security.pii import mask_common_pii
from backend.services.chat_service import answer_chat


def make_user():
    """Create a test user with chat and document permissions."""

    permissions = [
        SimpleNamespace(name="chat:use"),
        SimpleNamespace(name="documents:read"),
        SimpleNamespace(name="documents:upload"),
    ]

    role = SimpleNamespace(permissions=permissions)

    return SimpleNamespace(
        id=1,
        tenant_id="tenant-123",
        roles=[role],
    )


def make_workflow():
    """Create a successful mocked LangGraph workflow."""

    workflow = Mock()

    workflow.invoke.return_value = {
        "agent_output": {
            "status": "answered",
            "message": "The company policy explains the rules.",
            "citations": [],
        }
    }

    return workflow


def configure_summary_mocks(
    mock_get_summarization_service,
    mock_get_conversation_summary,
):
    """Configure summary dependencies for mocked database tests."""

    mock_get_conversation_summary.return_value = None

    mock_get_summarization_service.return_value.summarize.return_value = {
        "status": "skipped",
        "summary": "",
        "messages_summarized": 0,
        "summarized_through_message_id": None,
    }


@patch("backend.services.chat_service.save_message")
@patch("backend.services.chat_service.get_recent_messages")
@patch("backend.services.chat_service.get_user_conversation")
@patch("backend.services.chat_service.build_agent_workflow")
@patch("backend.services.chat_service.get_retrieval_evaluation_service")
@patch("backend.services.chat_service.get_advanced_retrieval_pipeline")
@patch("backend.services.chat_service.get_answer_generation_service")
@patch("backend.services.chat_service.get_conversation_summary")
@patch("backend.services.chat_service.get_conversation_summarization_service")
def test_answer_chat_invokes_workflow_with_history(
    mock_get_summarization_service,
    mock_get_conversation_summary,
    mock_get_answer_service,
    mock_get_pipeline,
    mock_get_evaluation_service,
    mock_build_workflow,
    mock_get_conversation,
    mock_get_history,
    mock_save_message,
):
    """Existing conversation history should be passed into LangGraph."""

    db = Mock()
    user = make_user()
    workflow = make_workflow()

    configure_summary_mocks(
        mock_get_summarization_service,
        mock_get_conversation_summary,
    )

    previous_messages = [
        SimpleNamespace(
            role="user",
            content="What is the company leave policy?",
        ),
        SimpleNamespace(
            role="assistant",
            content="The policy explains employee leave.",
        ),
    ]

    mock_get_conversation.return_value = Mock()
    mock_get_history.return_value = previous_messages
    mock_build_workflow.return_value = workflow

    mock_get_pipeline.return_value = Mock()
    mock_get_evaluation_service.return_value = Mock()
    mock_get_answer_service.return_value = Mock()

    result = answer_chat(
        question="How many days are allowed?",
        conversation_id="conversation-123",
        user=user,
        db=db,
    )

    mock_get_conversation.assert_called_once_with(
        db,
        conversation_id="conversation-123",
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    mock_get_history.assert_called_once_with(
        db,
        conversation_id="conversation-123",
        user_id=user.id,
        tenant_id=user.tenant_id,
        limit=10,
    )

    workflow.invoke.assert_called_once_with(
        {
            "question": mask_common_pii("How many days are allowed?"),
            "tenant_id": user.tenant_id,
            "permissions": [
                "chat:use",
                "documents:read",
                "documents:upload",
            ],
            "conversation_history": [
                {
                    "role": "user",
                    "content": "What is the company leave policy?",
                },
                {
                    "role": "assistant",
                    "content": "The policy explains employee leave.",
                },
            ],
            "conversation_summary": "",
        }
    )

    assert mock_save_message.call_count == 2

    assert mock_save_message.call_args_list[0].kwargs == {
        "conversation_id": "conversation-123",
        "user_id": user.id,
        "tenant_id": user.tenant_id,
        "role": "user",
        "content": mask_common_pii("How many days are allowed?"),
    }

    assert mock_save_message.call_args_list[1].kwargs == {
        "conversation_id": "conversation-123",
        "user_id": user.id,
        "tenant_id": user.tenant_id,
        "role": "assistant",
        "content": "The company policy explains the rules.",
    }

    assert result == {
        "answer": "The company policy explains the rules.",
        "conversation_id": "conversation-123",
        "status": "answered",
        "citations": [],
    }

    assert db.commit.call_count == 2


@patch("backend.services.chat_service.save_message")
@patch("backend.services.chat_service.get_recent_messages")
@patch("backend.services.chat_service.create_conversation")
@patch("backend.services.chat_service.build_agent_workflow")
@patch("backend.services.chat_service.get_retrieval_evaluation_service")
@patch("backend.services.chat_service.get_advanced_retrieval_pipeline")
@patch("backend.services.chat_service.get_answer_generation_service")
@patch("backend.services.chat_service.get_conversation_summary")
@patch("backend.services.chat_service.get_conversation_summarization_service")
def test_answer_chat_creates_conversation_and_persists_messages(
    mock_get_summarization_service,
    mock_get_conversation_summary,
    mock_get_answer_service,
    mock_get_pipeline,
    mock_get_evaluation_service,
    mock_build_workflow,
    mock_create_conversation,
    mock_get_history,
    mock_save_message,
):
    """A new conversation should be created and its messages persisted."""

    db = Mock()
    user = make_user()
    workflow = make_workflow()

    configure_summary_mocks(
        mock_get_summarization_service,
        mock_get_conversation_summary,
    )

    mock_get_history.return_value = []
    mock_build_workflow.return_value = workflow

    mock_get_pipeline.return_value = Mock()
    mock_get_evaluation_service.return_value = Mock()
    mock_get_answer_service.return_value = Mock()

    result = answer_chat(
        question="Tell me a joke.",
        conversation_id=None,
        user=user,
        db=db,
    )

    generated_id = result["conversation_id"]

    assert generated_id
    assert result["status"] == "answered"

    mock_create_conversation.assert_called_once_with(
        db,
        conversation_id=generated_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    mock_get_history.assert_called_once_with(
        db,
        conversation_id=generated_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
        limit=10,
    )

    workflow.invoke.assert_called_once_with(
        {
            "question": "Tell me a joke.",
            "tenant_id": user.tenant_id,
            "permissions": [
                "chat:use",
                "documents:read",
                "documents:upload",
            ],
            "conversation_history": [],
            "conversation_summary": "",
        }
    )

    assert mock_save_message.call_count == 2

    # Conversation, user message and assistant response are committed.
    assert db.commit.call_count == 3


@patch("backend.services.chat_service.get_user_conversation")
@patch("backend.services.chat_service.build_agent_workflow")
def test_answer_chat_rejects_another_users_conversation(
    mock_build_workflow,
    mock_get_conversation,
):
    """A conversation belonging to another user must not be accessed."""

    db = Mock()
    user = make_user()

    mock_get_conversation.return_value = None

    result = answer_chat(
        question="Show my previous messages.",
        conversation_id="another-users-conversation",
        user=user,
        db=db,
    )

    assert result["status"] == "error"
    assert result["conversation_id"] == "another-users-conversation"

    mock_build_workflow.assert_not_called()
    db.commit.assert_not_called()


@patch("backend.services.chat_service.save_message")
@patch("backend.services.chat_service.get_recent_messages")
@patch("backend.services.chat_service.get_user_conversation")
@patch("backend.services.chat_service.build_agent_workflow")
@patch("backend.services.chat_service.get_retrieval_evaluation_service")
@patch("backend.services.chat_service.get_advanced_retrieval_pipeline")
@patch("backend.services.chat_service.get_answer_generation_service")
@patch("backend.services.chat_service.get_conversation_summary")
@patch("backend.services.chat_service.get_conversation_summarization_service")
def test_answer_chat_preserves_user_message_when_workflow_fails(
    mock_get_summarization_service,
    mock_get_conversation_summary,
    mock_get_answer_service,
    mock_get_pipeline,
    mock_get_evaluation_service,
    mock_build_workflow,
    mock_get_conversation,
    mock_get_history,
    mock_save_message,
):
    """The user message remains committed after a workflow failure."""

    db = Mock()
    user = make_user()

    configure_summary_mocks(
        mock_get_summarization_service,
        mock_get_conversation_summary,
    )

    mock_get_conversation.return_value = Mock()
    mock_get_history.return_value = []

    mock_get_pipeline.return_value = Mock()
    mock_get_evaluation_service.return_value = Mock()
    mock_get_answer_service.return_value = Mock()

    mock_build_workflow.side_effect = RuntimeError("Internal test error")

    result = answer_chat(
        question="Find the leave policy.",
        conversation_id="conversation-456",
        user=user,
        db=db,
    )

    assert result["conversation_id"] == "conversation-456"
    assert result["status"] == "error"
    assert "internal error" in result["answer"].lower()

    assert mock_save_message.call_count == 1
    assert mock_save_message.call_args.kwargs["role"] == "user"

    assert db.commit.call_count == 1
    assert db.rollback.call_count == 1


@patch("backend.services.chat_service.save_message")
@patch("backend.services.chat_service.get_recent_messages")
@patch("backend.services.chat_service.get_user_conversation")
@patch("backend.services.chat_service.build_agent_workflow")
@patch("backend.services.chat_service.get_retrieval_evaluation_service")
@patch("backend.services.chat_service.get_advanced_retrieval_pipeline")
@patch("backend.services.chat_service.get_answer_generation_service")
@patch("backend.services.chat_service.get_conversation_summary")
@patch("backend.services.chat_service.get_conversation_summarization_service")
def test_answer_chat_handles_invalid_workflow_output(
    mock_get_summarization_service,
    mock_get_conversation_summary,
    mock_get_answer_service,
    mock_get_pipeline,
    mock_get_evaluation_service,
    mock_build_workflow,
    mock_get_conversation,
    mock_get_history,
    mock_save_message,
):
    """Invalid workflow output should return a controlled error."""

    db = Mock()
    user = make_user()

    configure_summary_mocks(
        mock_get_summarization_service,
        mock_get_conversation_summary,
    )

    workflow = Mock()
    workflow.invoke.return_value = {
        "agent_output": "invalid response",
    }

    mock_get_conversation.return_value = Mock()
    mock_get_history.return_value = []

    mock_get_pipeline.return_value = Mock()
    mock_get_evaluation_service.return_value = Mock()
    mock_get_answer_service.return_value = Mock()
    mock_build_workflow.return_value = workflow

    result = answer_chat(
        question="Find the company policy.",
        conversation_id="conversation-789",
        user=user,
        db=db,
    )

    assert result["status"] == "error"
    assert result["conversation_id"] == "conversation-789"

    assert mock_save_message.call_count == 1
    assert mock_save_message.call_args.kwargs["role"] == "user"

    assert db.commit.call_count == 1
    assert db.rollback.call_count == 1
