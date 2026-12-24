
"""Pydantic response schemas for agent execution tracing."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class AgentTraceEventResponse(BaseModel):
    """Public response for one workflow node execution."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    node_name: str
    event_status: str
    attempt_number: int
    started_at: datetime
    completed_at: datetime | None
    duration_ms: int | None
    error_type: str | None


class AgentTraceSummaryResponse(BaseModel):
    """Public summary of one agent execution."""

    model_config = ConfigDict(from_attributes=True)

    trace_id: str
    conversation_id: str
    selected_agent: str | None
    execution_status: str
    retry_count: int
    started_at: datetime
    completed_at: datetime | None
    duration_ms: int | None
    error_type: str | None


class AgentTraceDetailResponse(AgentTraceSummaryResponse):
    """Detailed execution trace including workflow node events."""

    events: list[AgentTraceEventResponse] = Field(
        default_factory=list,
    )


class AgentTraceListResponse(BaseModel):
    """Paginated response containing execution trace summaries."""

    items: list[AgentTraceSummaryResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
