
"""Database operations for agent execution tracing."""

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.models.agent_execution_trace import (
    AgentExecutionTrace,
    AgentTraceEvent,
)
from backend.models.conversation import Conversation


def calculate_duration_ms(
    started_at: datetime,
    completed_at: datetime,
) -> int:
    """Calculate duration safely with SQLite datetime values."""

    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)

    if completed_at.tzinfo is None:
        completed_at = completed_at.replace(tzinfo=timezone.utc)

    return max(
        0,
        int((completed_at - started_at).total_seconds() * 1000),
    )


def create_execution_trace(
    db: Session,
    *,
    trace_id: str,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
) -> AgentExecutionTrace:
    """Create a trace after verifying conversation ownership."""

    if not trace_id or not trace_id.strip():
        raise ValueError("Trace ID is required.")

    if not conversation_id or not conversation_id.strip():
        raise ValueError("Conversation ID is required.")

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("A valid user ID is required.")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    conversation_statement = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user_id,
        Conversation.tenant_id == tenant_id,
    )
    conversation = db.scalar(conversation_statement)

    if conversation is None:
        raise ValueError("Conversation was not found.")

    existing_trace = db.get(AgentExecutionTrace, trace_id)

    if existing_trace is not None:
        raise ValueError("Trace ID already exists.")

    trace = AgentExecutionTrace(
        trace_id=trace_id,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
        execution_status="running",
    )

    db.add(trace)
    db.flush()

    return trace


def create_trace_event(
    db: Session,
    *,
    trace_id: str,
    tenant_id: str,
    node_name: str,
) -> AgentTraceEvent:
    """Create a running event for one workflow node execution."""

    if not trace_id or not trace_id.strip():
        raise ValueError("Trace ID is required.")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    if not node_name or not node_name.strip():
        raise ValueError("Node name is required.")

    trace_statement = select(AgentExecutionTrace).where(
        AgentExecutionTrace.trace_id == trace_id,
        AgentExecutionTrace.tenant_id == tenant_id,
    )
    trace = db.scalar(trace_statement)

    if trace is None:
        raise ValueError("Execution trace was not found.")

    if trace.execution_status != "running":
        raise ValueError("Cannot add events to a completed trace.")

    attempt_statement = select(func.count(AgentTraceEvent.id)).where(
        AgentTraceEvent.trace_id == trace_id,
        AgentTraceEvent.node_name == node_name.strip(),
    )
    previous_attempts = db.scalar(attempt_statement) or 0

    event = AgentTraceEvent(
        trace_id=trace_id,
        node_name=node_name.strip(),
        event_status="running",
        attempt_number=previous_attempts + 1,
    )

    db.add(event)
    db.flush()

    return event


def complete_trace_event(
    db: Session,
    *,
    event_id: int,
    trace_id: str,
    tenant_id: str,
    event_status: str,
    error_type: str | None = None,
) -> AgentTraceEvent:
    """Mark a workflow node event as completed or failed."""

    if (
        not isinstance(event_id, int)
        or isinstance(event_id, bool)
        or event_id <= 0
    ):
        raise ValueError("A valid event ID is required.")

    if event_status not in {"completed", "failed", "skipped"}:
        raise ValueError("Invalid trace event status.")

    if error_type is not None and not isinstance(error_type, str):
        raise ValueError("Error type must be a string.")

    statement = (
        select(AgentTraceEvent)
        .join(
            AgentExecutionTrace,
            AgentExecutionTrace.trace_id == AgentTraceEvent.trace_id,
        )
        .where(
            AgentTraceEvent.id == event_id,
            AgentTraceEvent.trace_id == trace_id,
            AgentExecutionTrace.tenant_id == tenant_id,
        )
    )

    event = db.scalar(statement)

    if event is None:
        raise ValueError("Trace event was not found.")

    if event.event_status != "running":
        raise ValueError("Trace event has already been completed.")

    completed_at = datetime.now(timezone.utc)

    event.event_status = event_status
    event.completed_at = completed_at
    event.duration_ms = calculate_duration_ms(
        event.started_at,
        completed_at,
    )
    event.error_type = error_type[:100] if error_type else None

    db.flush()

    return event


def complete_execution_trace(
    db: Session,
    *,
    trace_id: str,
    user_id: int,
    tenant_id: str,
    execution_status: str,
    selected_agent: str | None = None,
    retry_count: int = 0,
    error_type: str | None = None,
) -> AgentExecutionTrace:
    """Mark an execution trace as completed or failed."""

    if execution_status not in {"completed", "failed"}:
        raise ValueError("Execution status must be completed or failed.")

    if not isinstance(retry_count, int) or isinstance(retry_count, bool):
        raise ValueError("Retry count must be an integer.")

    if retry_count < 0:
        raise ValueError("Retry count cannot be negative.")

    if selected_agent is not None and not isinstance(selected_agent, str):
        raise ValueError("Selected agent must be a string.")

    if error_type is not None and not isinstance(error_type, str):
        raise ValueError("Error type must be a string.")

    statement = select(AgentExecutionTrace).where(
        AgentExecutionTrace.trace_id == trace_id,
        AgentExecutionTrace.user_id == user_id,
        AgentExecutionTrace.tenant_id == tenant_id,
    )
    trace = db.scalar(statement)

    if trace is None:
        raise ValueError("Execution trace was not found.")

    if trace.execution_status != "running":
        raise ValueError("Execution trace has already been completed.")

    completed_at = datetime.now(timezone.utc)

    trace.execution_status = execution_status
    trace.selected_agent = selected_agent
    trace.retry_count = retry_count
    trace.completed_at = completed_at
    trace.duration_ms = calculate_duration_ms(
        trace.started_at,
        completed_at,
    )
    trace.error_type = error_type[:100] if error_type else None

    db.flush()

    return trace


def get_execution_trace(
    db: Session,
    *,
    trace_id: str,
    user_id: int,
    tenant_id: str,
) -> AgentExecutionTrace | None:
    """Retrieve a trace only for its owning user and tenant."""

    if not trace_id or not trace_id.strip():
        raise ValueError("Trace ID is required.")

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("A valid user ID is required.")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    statement = select(AgentExecutionTrace).where(
        AgentExecutionTrace.trace_id == trace_id,
        AgentExecutionTrace.user_id == user_id,
        AgentExecutionTrace.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def list_execution_traces(
    db: Session,
    *,
    user_id: int,
    tenant_id: str,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[AgentExecutionTrace], int]:
    """List execution traces belonging to one user and tenant."""

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("A valid user ID is required.")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError("Limit must be an integer.")

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100.")

    if not isinstance(offset, int) or isinstance(offset, bool):
        raise ValueError("Offset must be an integer.")

    if offset < 0:
        raise ValueError("Offset cannot be negative.")

    filters = (
        AgentExecutionTrace.user_id == user_id,
        AgentExecutionTrace.tenant_id == tenant_id,
    )

    count_statement = (
        select(func.count())
        .select_from(AgentExecutionTrace)
        .where(*filters)
    )

    total_count = db.scalar(count_statement) or 0

    list_statement = (
        select(AgentExecutionTrace)
        .where(*filters)
        .order_by(
            AgentExecutionTrace.started_at.desc(),
            AgentExecutionTrace.trace_id.desc(),
        )
        .offset(offset)
        .limit(limit)
    )

    traces = list(db.scalars(list_statement).all())

    return traces, total_count
