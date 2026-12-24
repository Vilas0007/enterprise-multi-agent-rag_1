
"""Database models for agent execution tracing."""

from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.core.database import Base


class AgentExecutionTrace(Base):
    """Store the overall execution details for one chat request."""

    __tablename__ = "agent_execution_traces"

    trace_id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )
    conversation_id: Mapped[str] = mapped_column(
        String(100),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tenant_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )
    selected_agent: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True,
    )
    execution_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="running",
        index=True,
    )
    retry_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    duration_ms: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    error_type: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    events: Mapped[list["AgentTraceEvent"]] = relationship(
        back_populates="trace",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AgentTraceEvent.started_at",
    )


class AgentTraceEvent(Base):
    """Store the execution result of one LangGraph workflow node."""

    __tablename__ = "agent_trace_events"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True,
    )
    trace_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("agent_execution_traces.trace_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    node_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    event_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )
    attempt_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    duration_ms: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    error_type: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    trace: Mapped["AgentExecutionTrace"] = relationship(
        back_populates="events",
    )
