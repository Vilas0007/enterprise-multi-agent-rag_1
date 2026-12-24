"""Tests for the LangGraph retrieval evaluator node."""

from unittest.mock import Mock

from backend.agents.retrieval_evaluator_node import (
    create_retrieval_evaluator_node,
)


def make_state():
    return {
        "question": "What is the company leave policy?",
        "tenant_id": "tenant-123",
        "retrieval_results": [
            {
                "score": 0.95,
                "payload": {
                    "tenant_id": "tenant-123",
                    "text": "Employees receive 20 days of annual leave.",
                },
            }
        ],
    }


def make_evaluation():
    return {
        "tenant_id": "tenant-123",
        "relevance_score": 0.95,
        "is_sufficient": True,
        "reasoning": "The retrieved chunk answers the question.",
        "evaluation_status": "success",
        "evaluated_chunks": 1,
    }


def test_evaluator_node_returns_evaluation():
    service = Mock()
    service.evaluate.return_value = make_evaluation()

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    result = node(make_state())

    assert result["retrieval_evaluation"]["relevance_score"] == 0.95
    assert result["retrieval_evaluation"]["is_sufficient"] is True
    assert result["error"] is None

    service.evaluate.assert_called_once_with(
        "What is the company leave policy?",
        make_state()["retrieval_results"],
        tenant_id="tenant-123",
    )


def test_evaluator_node_handles_empty_question():
    service = Mock()

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    state = make_state()
    state["question"] = " "

    result = node(state)

    assert result["retrieval_evaluation"] == {}
    assert result["error"] == "The evaluation question cannot be empty."
    service.evaluate.assert_not_called()


def test_evaluator_node_handles_missing_tenant():
    service = Mock()

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    state = make_state()
    state["tenant_id"] = " "

    result = node(state)

    assert result["retrieval_evaluation"] == {}
    assert result["error"] == "Tenant ID is required for evaluation."
    service.evaluate.assert_not_called()


def test_evaluator_node_rejects_invalid_results_type():
    service = Mock()

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    state = make_state()
    state["retrieval_results"] = None

    result = node(state)

    assert result["retrieval_evaluation"] == {}
    assert result["error"] == "Retrieved results must be a list."
    service.evaluate.assert_not_called()


def test_evaluator_node_rejects_wrong_tenant_response():
    service = Mock()

    evaluation = make_evaluation()
    evaluation["tenant_id"] = "another-tenant"
    service.evaluate.return_value = evaluation

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    result = node(make_state())

    assert result["retrieval_evaluation"] == {}
    assert result["error"] == "Evaluation returned an invalid tenant."


def test_evaluator_node_handles_service_exception():
    service = Mock()
    service.evaluate.side_effect = RuntimeError("Evaluation failed")

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    result = node(make_state())

    assert result["retrieval_evaluation"] == {}
    assert result["error"] == "Retrieval evaluation execution failed."


def test_evaluator_node_accepts_empty_retrieval_results():
    service = Mock()

    service.evaluate.return_value = {
        "tenant_id": "tenant-123",
        "relevance_score": 0.0,
        "is_sufficient": False,
        "reasoning": "No document chunks were retrieved.",
        "evaluation_status": "no_results",
        "evaluated_chunks": 0,
    }

    node = create_retrieval_evaluator_node(
        evaluation_service=service,
    )

    state = make_state()
    state["retrieval_results"] = []

    result = node(state)

    assert result["retrieval_evaluation"]["evaluation_status"] == "no_results"
    assert result["error"] is None
