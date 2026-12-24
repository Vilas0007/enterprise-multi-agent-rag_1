
import logging
from functools import lru_cache
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.agents.workflow import build_agent_workflow
from backend.repositories.conversation_repository import (
    create_conversation,
    get_conversation_summary,
    get_recent_messages,
    get_user_conversation,
    save_message,
)
from backend.security.pii import mask_common_pii
from backend.security.rbac import get_user_permissions
from backend.services.advanced_retrieval_pipeline import (
    AdvancedRetrievalPipeline,
)
from backend.services.agent_trace_service import (
    finish_execution_trace,
    start_execution_trace,
)
from backend.services.answer_generation_service import (
    AnswerGenerationService,
)
from backend.services.conversation_summarization_service import (
    ConversationSummarizationService,
)
from backend.services.retrieval_evaluation_service import (
    RetrievalEvaluationService,
)


logger = logging.getLogger(__name__)

CONVERSATION_HISTORY_LIMIT = 10


@lru_cache(maxsize=1)
def get_advanced_retrieval_pipeline() -> AdvancedRetrievalPipeline:
    return AdvancedRetrievalPipeline()


@lru_cache(maxsize=1)
def get_retrieval_evaluation_service() -> RetrievalEvaluationService:
    return RetrievalEvaluationService()


@lru_cache(maxsize=1)
def get_answer_generation_service() -> AnswerGenerationService:
    return AnswerGenerationService()


@lru_cache(maxsize=1)
def get_conversation_summarization_service() -> (
    ConversationSummarizationService
):
    return ConversationSummarizationService()


def _finish_trace_safely(
    db: Session,
    *,
    trace_id: str,
    user_id: int,
    tenant_id: str,
    success: bool,
    selected_agent: str | None = None,
    retry_count: int = 0,
    error: Exception | None = None,
) -> None:
    """Complete an execution trace without breaking the chat response."""

    try:
        finish_execution_trace(
            db,
            trace_id=trace_id,
            user_id=user_id,
            tenant_id=tenant_id,
            success=success,
            selected_agent=selected_agent,
            retry_count=retry_count,
            error=error,
        )

        db.commit()

    except Exception:
        db.rollback()

        logger.warning(
            "Could not complete agent execution trace.",
            exc_info=True,
        )


def answer_chat(
    question: str,
    conversation_id: str | None,
    user,
    db: Session,
) -> dict:
    """
    Process chat requests with persistent conversation memory and tracing.

    The user message is committed before workflow execution.
    The assistant message is committed after successful processing.

    Tracing is best-effort and does not change the API response contract.
    """

    current_conversation_id = conversation_id or str(uuid4())
    execution_trace = None
    workflow_result = None

    try:
        # ---------------------------------------------------------
        # 1. Validate request data.
        # ---------------------------------------------------------

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(user.id, int) or isinstance(user.id, bool):
            raise ValueError("A valid authenticated user is required.")

        if user.id <= 0:
            raise ValueError("A valid authenticated user is required.")

        if not isinstance(user.tenant_id, str) or not user.tenant_id.strip():
            raise ValueError("A valid tenant is required.")

        safe_question = mask_common_pii(question.strip())

        # ---------------------------------------------------------
        # 2. Create or validate conversation ownership.
        # ---------------------------------------------------------

        if conversation_id:
            conversation = get_user_conversation(
                db,
                conversation_id=current_conversation_id,
                user_id=user.id,
                tenant_id=user.tenant_id,
            )

            if conversation is None:
                raise ValueError("Conversation was not found.")

        else:
            create_conversation(
                db,
                conversation_id=current_conversation_id,
                user_id=user.id,
                tenant_id=user.tenant_id,
            )

            db.commit()

        # ---------------------------------------------------------
        # 3. Load previous conversation history.
        # ---------------------------------------------------------

        previous_messages = get_recent_messages(
            db,
            conversation_id=current_conversation_id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            limit=CONVERSATION_HISTORY_LIMIT,
        )

        conversation_history = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in previous_messages
        ]

        # ---------------------------------------------------------
        # 4. Load existing conversation summary.
        # ---------------------------------------------------------

        existing_summary = get_conversation_summary(
            db,
            conversation_id=current_conversation_id,
            user_id=user.id,
            tenant_id=user.tenant_id,
        )

        conversation_summary = (
            existing_summary.summary
            if existing_summary is not None
            else ""
        )

        # ---------------------------------------------------------
        # 5. Persist user message.
        # ---------------------------------------------------------

        save_message(
            db,
            conversation_id=current_conversation_id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="user",
            content=safe_question,
        )

        # Preserve the user message if later processing fails.
        db.commit()

        # ---------------------------------------------------------
        # 6. Generate or update rolling conversation summary.
        # ---------------------------------------------------------

        summarization_service = (
            get_conversation_summarization_service()
        )

        try:
            summary_result = summarization_service.summarize(
                db,
                conversation_id=current_conversation_id,
                user_id=user.id,
                tenant_id=user.tenant_id,
                keep_recent=CONVERSATION_HISTORY_LIMIT,
            )

            if not isinstance(summary_result, dict):
                raise ValueError(
                    "Summarization service returned an invalid response."
                )

            summary_status = summary_result.get("status")

            if summary_status not in {"summarized", "skipped"}:
                raise ValueError(
                    "Summarization service returned an invalid status."
                )

            returned_summary = summary_result.get("summary")

            if not isinstance(returned_summary, str):
                raise ValueError(
                    "Summarization service returned an invalid summary."
                )

            conversation_summary = returned_summary.strip()

            if summary_status == "summarized":
                db.commit()

        except Exception:
            db.rollback()

            logger.exception(
                "Conversation summarization failed; "
                "continuing with existing conversation memory."
            )

        # ---------------------------------------------------------
        # 7. Start one execution trace for this chat request.
        # ---------------------------------------------------------

        # Use real SQLAlchemy sessions for tracing. Mock sessions used
        # by isolated unit tests should not create database trace records.
        if isinstance(db, Session):
            try:
                execution_trace = start_execution_trace(
                    db,
                    conversation_id=current_conversation_id,
                    user_id=user.id,
                    tenant_id=user.tenant_id,
                )

                # Persist the trace before workflow execution begins.
                db.commit()

            except Exception:
                db.rollback()
                execution_trace = None

                logger.warning(
                    "Could not start agent execution trace. "
                    "Chat processing will continue without tracing.",
                    exc_info=True,
                )

        # ---------------------------------------------------------
        # 8. Initialize agent services and build workflow.
        # ---------------------------------------------------------

        pipeline = get_advanced_retrieval_pipeline()
        evaluation_service = get_retrieval_evaluation_service()
        answer_generation_service = get_answer_generation_service()

        workflow_arguments = {
            "db": db,
            "pipeline": pipeline,
            "evaluation_service": evaluation_service,
            "top_k": 5,
            "answer_generation_service": answer_generation_service,
        }

        if execution_trace is not None:
            workflow_arguments["trace_id"] = execution_trace.trace_id
            workflow_arguments["trace_tenant_id"] = user.tenant_id

        workflow = build_agent_workflow(**workflow_arguments)

        permissions = sorted(get_user_permissions(user))

        # ---------------------------------------------------------
        # 9. Invoke LangGraph with conversation memory.
        # ---------------------------------------------------------

        workflow_result = workflow.invoke(
            {
                "question": safe_question,
                "tenant_id": user.tenant_id,
                "permissions": permissions,
                "conversation_history": conversation_history,
                "conversation_summary": conversation_summary,
            }
        )

        if not isinstance(workflow_result, dict):
            raise ValueError("Workflow returned an invalid response.")

        agent_output = workflow_result.get("agent_output", {})

        if not isinstance(agent_output, dict):
            raise ValueError("Workflow returned an invalid response.")

        answer = agent_output.get("message")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Workflow returned an empty answer.")

        answer = answer.strip()

        status = agent_output.get("status", "error")

        if not isinstance(status, str):
            raise ValueError("Workflow returned an invalid status.")

        # ---------------------------------------------------------
        # 10. Persist assistant response.
        # ---------------------------------------------------------

        save_message(
            db,
            conversation_id=current_conversation_id,
            user_id=user.id,
            tenant_id=user.tenant_id,
            role="assistant",
            content=answer,
        )

        db.commit()

        # ---------------------------------------------------------
        # 11. Complete execution trace.
        # ---------------------------------------------------------

        if execution_trace is not None:
            selected_agent = workflow_result.get("selected_agent")

            if not isinstance(selected_agent, str):
                selected_agent = None

            retry_count = workflow_result.get("retry_count", 0)

            if (
                not isinstance(retry_count, int)
                or isinstance(retry_count, bool)
                or retry_count < 0
            ):
                retry_count = 0

            _finish_trace_safely(
                db,
                trace_id=execution_trace.trace_id,
                user_id=user.id,
                tenant_id=user.tenant_id,
                success=status != "error",
                selected_agent=selected_agent,
                retry_count=retry_count,
            )

        # ---------------------------------------------------------
        # 12. Preserve the existing API response contract.
        # ---------------------------------------------------------

        response = {
            "answer": answer,
            "conversation_id": current_conversation_id,
            "status": status,
        }

        if "documents" in agent_output:
            documents = agent_output["documents"]

            if not isinstance(documents, list):
                raise ValueError("Workflow returned invalid document data.")

            response["documents"] = documents

        if "citations" in agent_output:
            citations = agent_output["citations"]

            if not isinstance(citations, list):
                raise ValueError("Workflow returned invalid citation data.")

            response["citations"] = citations

        return response

    except Exception as error:
        db.rollback()

        logger.exception("Chat processing failed")

        # Preserve the failure in the trace, if one was started.
        if execution_trace is not None:
            selected_agent = None
            retry_count = 0

            if isinstance(workflow_result, dict):
                selected_agent = workflow_result.get("selected_agent")

                if not isinstance(selected_agent, str):
                    selected_agent = None

                returned_retry_count = workflow_result.get(
                    "retry_count",
                    0,
                )

                if (
                    isinstance(returned_retry_count, int)
                    and not isinstance(returned_retry_count, bool)
                    and returned_retry_count >= 0
                ):
                    retry_count = returned_retry_count

            _finish_trace_safely(
                db,
                trace_id=execution_trace.trace_id,
                user_id=user.id,
                tenant_id=user.tenant_id,
                success=False,
                selected_agent=selected_agent,
                retry_count=retry_count,
                error=error,
            )

        return {
            "answer": (
                "An internal error occurred while processing your request."
            ),
            "conversation_id": current_conversation_id,
            "status": "error",
        }
