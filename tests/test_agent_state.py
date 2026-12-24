"""Tests for the LangGraph shared agent state."""

from typing import is_typeddict

from backend.agents.state import AgentState


def test_agent_state_is_typed_dict():
    """AgentState must be a TypedDict."""

    assert is_typeddict(AgentState)


def test_agent_state_accepts_required_fields():
    """The initial state must accept question and tenant ID."""

    state: AgentState = {
        "question": "What is the company leave policy?",
        "tenant_id": "tenant-123",
    }

    assert state["question"] == "What is the company leave policy?"
    assert state["tenant_id"] == "tenant-123"


def test_agent_state_accepts_retrieval_results():
    """The retrieval node must be able to add retrieved chunks."""

    state: AgentState = {
        "question": "Explain the leave policy",
        "tenant_id": "tenant-123",
        "retrieval_results": [
            {
                "id": "chunk-1",
                "score": 0.95,
                "payload": {
                    "tenant_id": "tenant-123",
                    "text": "Employees receive annual leave.",
                },
            }
        ],
    }

    assert len(state["retrieval_results"]) == 1
    assert state["retrieval_results"][0]["payload"]["tenant_id"] == "tenant-123"


def test_agent_state_accepts_supervisor_decision():
    """The supervisor must be able to add its routing decision."""

    state: AgentState = {
        "question": "Find information about leave",
        "tenant_id": "tenant-123",
        "selected_agent": "retrieval",
        "route_reason": "The question requires document retrieval.",
    }

    assert state["selected_agent"] == "retrieval"
    assert state["route_reason"] is not None


def test_agent_state_accepts_retrieval_evaluation():
    """The evaluator must be able to add its evaluation result."""

    state: AgentState = {
        "question": "Explain the leave policy",
        "tenant_id": "tenant-123",
        "retrieval_evaluation": {
            "tenant_id": "tenant-123",
            "relevance_score": 0.95,
            "is_sufficient": True,
            "reasoning": "Retrieved context answers the question.",
            "evaluation_status": "success",
            "evaluated_chunks": 2,
        },
    }

    assert state["retrieval_evaluation"]["relevance_score"] == 0.95
    assert state["retrieval_evaluation"]["is_sufficient"] is True


def test_agent_state_accepts_agent_error():
    """The graph state must support error information."""

    state: AgentState = {
        "question": "Find a document",
        "tenant_id": "tenant-123",
        "error": "Retrieval service unavailable",
    }

    assert state["error"] == "Retrieval service unavailable"
