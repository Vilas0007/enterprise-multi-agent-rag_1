
"""Rule-based supervisor agent for routing user requests."""

import re
from typing import Any

from backend.agents.state import AgentState, AgentName


DOCUMENT_INTENT_PHRASES = (
    "list documents",
    "list my documents",
    "show documents",
    "show my documents",
    "view documents",
    "view my documents",
    "my documents",
    "uploaded documents",
    "document list",
    "search documents",
    "search document",
    "find documents",
    "find document",
    "document details",
    "show document",
    "get document",
    "document id",
    "file id",
    "upload document",
    "upload a document",
    "upload file",
    "upload a file",
)

RETRIEVAL_INTENT_WORDS = (
    "what",
    "why",
    "how",
    "explain",
    "describe",
    "summarize",
    "summary",
    "find",
    "search",
    "according to",
    "policy",
    "policies",
    "rules",
    "procedure",
    "information",
    "details",
    "entitlement",
    "confidentiality",
)


def _normalize_question(question: str) -> str:
    """Normalize a question before checking its intent."""

    normalized = question.lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized


def classify_question(question: str) -> tuple[AgentName, str]:
    """Classify a user question into a supported agent."""

    normalized_question = _normalize_question(question)

    if not normalized_question:
        return "unsupported", "The question is empty."

    # Check document-management intent first.
    for phrase in DOCUMENT_INTENT_PHRASES:
        if phrase in normalized_question:
            return (
                "document",
                f"The request matches the document operation: '{phrase}'.",
            )

    # Document ID lookups are document-management operations.
    if re.search(
        r"\b(?:document|file)\s*(?:id\s*)?#?\s*\d+\b",
        normalized_question,
    ):
        return (
            "document",
            "The request contains a document or file ID.",
        )

    # Check whether the user is asking about document content.
    words = set(re.findall(r"\b[\w']+\b", normalized_question))

    for intent_word in RETRIEVAL_INTENT_WORDS:
        if (
            intent_word in words
            or intent_word in normalized_question
        ):
            return (
                "retrieval",
                "The request appears to ask for information from documents.",
            )

    return (
        "unsupported",
        "The request does not match a supported document or retrieval intent.",
    )


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """LangGraph-compatible supervisor node."""

    question = state.get("question", "")

    selected_agent, route_reason = classify_question(question)

    return {
        "selected_agent": selected_agent,
        "route_reason": route_reason,
    }
