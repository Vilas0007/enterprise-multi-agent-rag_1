
"""Service functions for agent execution tracing."""

from uuid import uuid4

from sqlalchemy.orm import Session

from backend.models.agent_execution_trace import (
    AgentExecutionTrace,
    AgentTraceEvent,
)
from backend.repositories.agent_trace_repository import (
    complete_execution_trace,
    complete_trace_event,
    create_execution_trace,
    create_trace_event,
    get_execution_trace,
    list_execution_traces as repository_list_execution_traces,
)


def start_execution_trace(
    db: Session,
    *,
    conversation_id: str,
    user_id: int,
    tenant_id: str,
) -> AgentExecutionTrace:
    """Start a new trace for one chat execution."""

    trace_id = str(uuid4())

    return create_execution_trace(
        db,
        trace_id=trace_id,
        conversation_id=conversation_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )


def start_node_event(
    db: Session,
    *,
    trace_id: str,
    tenant_id: str,
    node_name: str,
) -> AgentTraceEvent:
    """Record the beginning of a workflow node execution."""

    return create_trace_event(
        db,
        trace_id=trace_id,
        tenant_id=tenant_id,
        node_name=node_name,
    )


def finish_node_event(
    db: Session,
    *,
    event_id: int,
    trace_id: str,
    tenant_id: str,
    success: bool,
    error: Exception | None = None,
) -> AgentTraceEvent:
    """Record the result of a workflow node execution."""

    if not isinstance(success, bool):
        raise ValueError("Success must be a boolean.")

    if error is not None and not isinstance(error, Exception):
        raise ValueError("Error must be an exception or None.")

    event_status = "completed" if success else "failed"
    error_type = type(error).__name__ if error is not None else None

    return complete_trace_event(
        db,
        event_id=event_id,
        trace_id=trace_id,
        tenant_id=tenant_id,
        event_status=event_status,
        error_type=error_type,
    )


def finish_execution_trace(
    db: Session,
    *,
    trace_id: str,
    user_id: int,
    tenant_id: str,
    success: bool,
    selected_agent: str | None = None,
    retry_count: int = 0,
    error: Exception | None = None,
) -> AgentExecutionTrace:
    """Record the final result of a complete workflow execution."""

    if not isinstance(success, bool):
        raise ValueError("Success must be a boolean.")

    if error is not None and not isinstance(error, Exception):
        raise ValueError("Error must be an exception or None.")

    execution_status = "completed" if success else "failed"
    error_type = type(error).__name__ if error is not None else None

    return complete_execution_trace(
        db,
        trace_id=trace_id,
        user_id=user_id,
        tenant_id=tenant_id,
        execution_status=execution_status,
        selected_agent=selected_agent,
        retry_count=retry_count,
        error_type=error_type,
    )


def fetch_execution_trace(
    db: Session,
    *,
    trace_id: str,
    user_id: int,
    tenant_id: str,
) -> AgentExecutionTrace | None:
    """Fetch a trace belonging to the specified user and tenant."""

    return get_execution_trace(
        db,
        trace_id=trace_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )


def list_execution_traces(
    db: Session,
    *,
    user_id: int,
    tenant_id: str,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[AgentExecutionTrace], int]:
    """List traces belonging to one user and tenant."""

    return repository_list_execution_traces(
        db,
        user_id=user_id,
        tenant_id=tenant_id,
        limit=limit,
        offset=offset,
    )
