"""API endpoints for agent execution observability."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.models.user import User
from backend.schemas.agent_trace import (
    AgentTraceDetailResponse,
    AgentTraceListResponse,
)
from backend.security.dependencies import require_permission
from backend.services.agent_trace_service import (
    fetch_execution_trace,
    list_execution_traces,
)

router = APIRouter(prefix="/traces", tags=["Observability"])


@router.get("/", response_model=AgentTraceListResponse)
def get_execution_traces(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(require_permission("chat:use")),
    db: Session = Depends(get_db),
) -> AgentTraceListResponse:
    """Return paginated execution traces belonging to the current user."""

    traces, total = list_execution_traces(
        db,
        user_id=user.id,
        tenant_id=user.tenant_id,
        limit=limit,
        offset=offset,
    )

    return AgentTraceListResponse(
        items=traces,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{trace_id}", response_model=AgentTraceDetailResponse)
def get_execution_trace(
    trace_id: str,
    user: User = Depends(require_permission("chat:use")),
    db: Session = Depends(get_db),
) -> AgentTraceDetailResponse:
    """Return one execution trace and its node events."""

    trace = fetch_execution_trace(
        db,
        trace_id=trace_id,
        user_id=user.id,
        tenant_id=user.tenant_id,
    )

    if trace is None:
        raise HTTPException(
            status_code=404,
            detail="Execution trace was not found.",
        )

    # Load node events while the database session is still available.
    list(trace.events)

    return AgentTraceDetailResponse.model_validate(trace)
