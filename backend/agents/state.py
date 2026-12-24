from typing import Any, Literal, NotRequired, TypedDict


AgentName = Literal[
    "retrieval",
    "document",
    "unsupported",
]

CorrectionStatus = Literal[
    "success",
    "fallback",
    "stopped",
]


class ConversationHistoryMessage(TypedDict):
    """One previous message in a conversation."""

    role: Literal["user", "assistant"]
    content: str


class AgentState(TypedDict):
    # Initial user input
    question: str
    tenant_id: str

    # User authorization information
    permissions: NotRequired[list[str]]

    # Persistent conversation context
    conversation_history: NotRequired[list[ConversationHistoryMessage]]

    # Rolling summary of older conversation messages
    conversation_summary: NotRequired[str]

    # Supervisor output
    selected_agent: NotRequired[AgentName]
    route_reason: NotRequired[str]

    # Retrieval agent output
    retrieval_results: NotRequired[list[dict[str, Any]]]
    retrieval_metadata: NotRequired[dict[str, Any]]
    retrieval_evaluation: NotRequired[dict[str, Any]]

    # Corrective RAG and reflection state
    original_question: NotRequired[str]
    current_query: NotRequired[str]

    retry_count: NotRequired[int]
    max_retries: NotRequired[int]

    needs_correction: NotRequired[bool]
    correction_reason: NotRequired[str]
    corrected_query: NotRequired[str]
    correction_status: NotRequired[CorrectionStatus]

    # Final agent output
    agent_output: NotRequired[dict[str, Any]]

    # Error information
    error: NotRequired[str]