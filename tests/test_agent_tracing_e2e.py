
"""End-to-end tests for agent execution tracing.

These tests use:
- A real in-memory SQLite database.
- Real conversation and trace database records.
- The actual compiled LangGraph workflow.
- Mocked retrieval, evaluation, and answer-generation services.

No external AI API calls are made.
"""

from unittest.mock import Mock

from sqlalchemy import select

from backend.agents.workflow import build_agent_workflow
from backend.models.agent_execution_trace import (
    AgentExecutionTrace,
    AgentTraceEvent,
)
from backend.models.conversation import Conversation
from backend.models.user import User
from backend.services.agent_trace_service import (
    fetch_execution_trace,
    finish_execution_trace,
    start_execution_trace,
)


TENANT_ID = "tenant-tracing-e2e"
OTHER_TENANT_ID = "other-tenant"
USER_EMAIL = "tracing-e2e@example.com"


def make_retrieval_response(query="What is the leave policy?"):
    """Create a valid retrieval response for the test tenant."""

    return {
        "tenant_id": TENANT_ID,
        "original_query": query,
        "rewritten_query": query,
        "was_rewritten": False,
        "rewrite_status": "success",
        "top_k": 5,
        "candidate_limit": 15,
        "hybrid_candidate_count": 10,
        "rrf_candidate_count": 8,
        "mmr_result_count": 1,
        "final_result_count": 1,
        "results": [
            {
                "payload": {
                    "document_id": 10,
                    "chunk_id": 25,
                    "chunk_index": 2,
                    "tenant_id": TENANT_ID,
                    "text": "Employees receive annual leave.",
                },
                "score": 0.95,
            }
        ],
    }


def make_evaluation(is_sufficient=True):
    """Create a valid retrieval evaluation response."""

    return {
        "tenant_id": TENANT_ID,
        "relevance_score": 0.95 if is_sufficient else 0.25,
        "is_sufficient": is_sufficient,
        "reasoning": (
            "The retrieved context answers the question."
            if is_sufficient
            else "The retrieved context is missing important evidence."
        ),
        "evaluation_status": "success",
        "evaluated_chunks": 1,
    }


def make_answer():
    """Create a grounded answer response."""

    return {
        "status": "answered",
        "answer": "Employees receive annual leave. [S1]",
        "citations": [
            {
                "source_id": "S1",
                "document_id": 10,
                "filename": "Company_Policy.pdf",
                "chunk_id": 25,
                "chunk_index": 2,
            }
        ],
    }


def create_user_and_conversation(db):
    """Create real database records required by tracing."""

    user = User(
        email=USER_EMAIL,
        full_name="Tracing Test User",
        hashed_password="test-password-hash",
        tenant_id=TENANT_ID,
    )

    db.add(user)
    db.flush()

    conversation = Conversation(
        id="tracing-e2e-conversation",
        user_id=user.id,
        tenant_id=TENANT_ID,
    )

    db.add(conversation)
    db.commit()

    return user, conversation


def create_trace(db, user, conversation):
    """Create and persist one execution trace."""

    trace = start_execution_trace(
        db,
        conversation_id=conversation.id,
        user_id=user.id,
        tenant_id=TENANT_ID,
    )

    db.commit()

    return trace


def build_test_workflow(
    db,
    trace_id,
    *,
    pipeline=None,
    evaluation_service=None,
    answer_service=None,
    query_rewrite_service=None,
):
    """Build the actual workflow with tracing enabled."""

    if pipeline is None:
        pipeline = Mock()
        pipeline.search.return_value = make_retrieval_response()

    if evaluation_service is None:
        evaluation_service = Mock()
        evaluation_service.evaluate.return_value = make_evaluation()

    if answer_service is None:
        answer_service = Mock()
        answer_service.generate.return_value = make_answer()

    if query_rewrite_service is None:
        query_rewrite_service = Mock()

    workflow = build_agent_workflow(
        db=db,
        pipeline=pipeline,
        evaluation_service=evaluation_service,
        top_k=5,
        answer_generation_service=answer_service,
        query_rewrite_service=query_rewrite_service,
        max_retries=1,
        trace_id=trace_id,
        trace_tenant_id=TENANT_ID,
    )

    return workflow, pipeline, evaluation_service, answer_service


def make_state(question):
    """Create the initial workflow state."""

    return {
        "question": question,
        "tenant_id": TENANT_ID,
        "permissions": [
            "chat:use",
            "documents:read",
        ],
    }


def load_trace_events(db, trace_id):
    """Load persisted events belonging to one trace."""

    statement = (
        select(AgentTraceEvent)
        .where(AgentTraceEvent.trace_id == trace_id)
        .order_by(
            AgentTraceEvent.started_at,
            AgentTraceEvent.id,
        )
    )

    return list(db.scalars(statement).all())


def test_successful_workflow_persists_execution_trace(db_session):
    """A successful workflow should persist its trace and node events."""

    user, conversation = create_user_and_conversation(db_session)
    trace = create_trace(db_session, user, conversation)

    workflow, pipeline, evaluation_service, answer_service = (
        build_test_workflow(
            db_session,
            trace.trace_id,
        )
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["agent_output"]["status"] == "answered"
    assert result["error"] is None

    pipeline.search.assert_called_once()
    evaluation_service.evaluate.assert_called_once()
    answer_service.generate.assert_called_once()

    finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=TENANT_ID,
        success=True,
        selected_agent=result["selected_agent"],
        retry_count=result.get("retry_count", 0),
    )
    db_session.commit()

    persisted_trace = db_session.get(
        AgentExecutionTrace,
        trace.trace_id,
    )

    assert persisted_trace is not None
    assert persisted_trace.execution_status == "completed"
    assert persisted_trace.selected_agent == "retrieval"
    assert persisted_trace.retry_count == 0
    assert persisted_trace.completed_at is not None
    assert persisted_trace.duration_ms is not None

    events = load_trace_events(db_session, trace.trace_id)

    assert len(events) > 0

    event_names = {event.node_name for event in events}

    assert "initialize" in event_names
    assert "supervisor" in event_names
    assert "retrieval" in event_names
    assert "evaluator" in event_names
    assert "answer_generation" in event_names
    assert "response" in event_names

    assert all(
        event.event_status == "completed"
        for event in events
    )

    assert all(
        event.completed_at is not None
        for event in events
    )


def test_corrective_retrieval_persists_two_retrieval_attempts(
    db_session,
):
    """Corrective RAG should create separate retrieval events."""

    user, conversation = create_user_and_conversation(db_session)
    trace = create_trace(db_session, user, conversation)

    pipeline = Mock()
    pipeline.search.side_effect = [
        make_retrieval_response(),
        make_retrieval_response(
            "Improved company employee annual leave policy search"
        ),
    ]

    evaluation_service = Mock()
    evaluation_service.evaluate.side_effect = [
        make_evaluation(False),
        make_evaluation(True),
    ]

    answer_service = Mock()
    answer_service.generate.return_value = make_answer()

    query_rewrite_service = Mock()
    query_rewrite_service.correct_query.return_value = {
        "original_query": "What is the company leave policy?",
        "corrected_query": (
            "Improved company employee annual leave policy search"
        ),
        "tenant_id": TENANT_ID,
        "was_corrected": True,
        "correction_status": "success",
    }

    workflow, _, _, _ = build_test_workflow(
        db_session,
        trace.trace_id,
        pipeline=pipeline,
        evaluation_service=evaluation_service,
        answer_service=answer_service,
        query_rewrite_service=query_rewrite_service,
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["agent_output"]["status"] == "answered"
    assert result["retry_count"] == 1

    assert pipeline.search.call_count == 2
    assert evaluation_service.evaluate.call_count == 2
    assert query_rewrite_service.correct_query.call_count == 1

    finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=TENANT_ID,
        success=True,
        selected_agent=result["selected_agent"],
        retry_count=result["retry_count"],
    )
    db_session.commit()

    events = load_trace_events(db_session, trace.trace_id)

    retrieval_events = [
        event
        for event in events
        if event.node_name == "retrieval"
    ]

    assert len(retrieval_events) == 2

    attempt_numbers = sorted(
        event.attempt_number
        for event in retrieval_events
    )

    assert attempt_numbers == [1, 2]

    assert all(
        event.event_status == "completed"
        for event in retrieval_events
    )

    persisted_trace = db_session.get(
        AgentExecutionTrace,
        trace.trace_id,
    )

    assert persisted_trace.retry_count == 1
    assert persisted_trace.execution_status == "completed"


def test_failed_workflow_persists_failed_execution_trace(db_session):
    """A failed workflow should be recorded as a failed execution."""

    user, conversation = create_user_and_conversation(db_session)
    trace = create_trace(db_session, user, conversation)

    pipeline = Mock()
    pipeline.search.side_effect = RuntimeError(
        "Private database failure details"
    )

    workflow, _, _, _ = build_test_workflow(
        db_session,
        trace.trace_id,
        pipeline=pipeline,
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["agent_output"]["status"] == "error"
    assert result["error"] == "Advanced retrieval execution failed."

    finish_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=TENANT_ID,
        success=False,
        selected_agent=result.get("selected_agent"),
        retry_count=result.get("retry_count", 0),
        error=RuntimeError("Advanced retrieval execution failed."),
    )
    db_session.commit()

    persisted_trace = db_session.get(
        AgentExecutionTrace,
        trace.trace_id,
    )

    assert persisted_trace.execution_status == "failed"
    assert persisted_trace.error_type == "RuntimeError"
    assert persisted_trace.completed_at is not None

    # Raw exception messages must not be stored in trace metadata.
    assert (
        "Private database failure details"
        not in str(persisted_trace.error_type)
    )


def test_trace_fetch_respects_user_and_tenant_isolation(db_session):
    """A trace must only be accessible to its owner and tenant."""

    user, conversation = create_user_and_conversation(db_session)
    trace = create_trace(db_session, user, conversation)

    # The correct owner can retrieve the trace.
    result = fetch_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=TENANT_ID,
    )

    assert result is not None
    assert result.trace_id == trace.trace_id

    # Another user cannot retrieve the trace.
    other_user = User(
        email="another-tracing-user@example.com",
        full_name="Another User",
        hashed_password="test-password-hash",
        tenant_id=TENANT_ID,
    )

    db_session.add(other_user)
    db_session.commit()

    other_user_result = fetch_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=other_user.id,
        tenant_id=TENANT_ID,
    )

    assert other_user_result is None

    # The correct user with another tenant cannot retrieve it.
    other_tenant_result = fetch_execution_trace(
        db_session,
        trace_id=trace.trace_id,
        user_id=user.id,
        tenant_id=OTHER_TENANT_ID,
    )

    assert other_tenant_result is None


def test_trace_schema_does_not_contain_raw_conversation_content():
    """Trace tables must not define raw question or answer columns."""

    trace_columns = set(AgentExecutionTrace.__table__.columns.keys())
    event_columns = set(AgentTraceEvent.__table__.columns.keys())

    forbidden_columns = {
        "question",
        "answer",
        "prompt",
        "document_content",
        "api_key",
    }

    assert trace_columns.isdisjoint(forbidden_columns)
    assert event_columns.isdisjoint(forbidden_columns)
