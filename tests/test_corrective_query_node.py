
from unittest.mock import Mock

import pytest

from backend.agents.corrective_query_node import (
    create_corrective_query_node,
)


def make_state(
    *,
    needs_correction=True,
    query="Company data security policy",
    evaluation=None,
    retry_count=0,
    max_retries=1,
):
    if evaluation is None:
        evaluation = {
            "evaluation_status": "success",
            "is_sufficient": False,
            "score": 0.2,
            "reasoning": (
                "Missing confidentiality requirements "
                "and data protection procedures."
            ),
        }

    return {
        "question": "What is the company's data security policy?",
        "tenant_id": "tenant-1",
        "current_query": query,
        "needs_correction": needs_correction,
        "retrieval_evaluation": evaluation,
        "retry_count": retry_count,
        "max_retries": max_retries,
    }


def make_service_result(
    corrected_query="Company data security policy confidentiality rules",
):
    return {
        "original_query": "Company data security policy",
        "corrected_query": corrected_query,
        "tenant_id": "tenant-1",
        "was_corrected": True,
        "correction_status": "success",
    }


def test_corrective_query_node_generates_new_query():
    service = Mock()
    service.correct_query.return_value = make_service_result()

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state())

    assert result["current_query"] == (
        "Company data security policy confidentiality rules"
    )
    assert result["corrected_query"] == result["current_query"]
    assert result["original_question"] == (
        "What is the company's data security policy?"
    )
    assert result["retry_count"] == 1
    assert result["needs_correction"] is False
    assert result["correction_status"] == "success"

    service.correct_query.assert_called_once()


def test_corrective_query_node_preserves_original_question():
    service = Mock()
    service.correct_query.return_value = make_service_result()

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    state = make_state()
    result = node(state)

    assert result["original_question"] == state["question"]
    assert result["current_query"] != state["question"]


def test_corrective_query_node_does_not_run_when_not_requested():
    service = Mock()

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state(needs_correction=False))

    assert result["needs_correction"] is False
    assert result["correction_status"] == "stopped"
    service.correct_query.assert_not_called()


def test_corrective_query_node_stops_on_evaluation_failure():
    service = Mock()

    evaluation = {
        "evaluation_status": "fallback",
        "is_sufficient": False,
        "reasoning": "Evaluation failed.",
    }

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state(evaluation=evaluation))

    assert result["needs_correction"] is False
    assert result["correction_status"] == "stopped"
    service.correct_query.assert_not_called()


def test_corrective_query_node_stops_when_context_is_sufficient():
    service = Mock()

    evaluation = {
        "evaluation_status": "success",
        "is_sufficient": True,
        "reasoning": "Enough evidence was found.",
    }

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state(evaluation=evaluation))

    assert result["needs_correction"] is False
    service.correct_query.assert_not_called()


def test_corrective_query_node_stops_when_retry_limit_is_reached():
    service = Mock()

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(
        make_state(
            retry_count=1,
            max_retries=1,
        )
    )

    assert result["needs_correction"] is False
    assert result["correction_status"] == "stopped"
    service.correct_query.assert_not_called()


def test_corrective_query_node_stops_when_service_falls_back():
    service = Mock()
    service.correct_query.return_value = {
        "corrected_query": "Company data security policy",
        "tenant_id": "tenant-1",
        "correction_status": "fallback",
        "was_corrected": False,
    }

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state())

    assert result["needs_correction"] is False
    assert result["correction_status"] == "fallback"
    assert result["retry_count"] == 0


def test_corrective_query_node_stops_when_query_did_not_change():
    service = Mock()
    service.correct_query.return_value = make_service_result(
        "Company data security policy"
    )

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state())

    assert result["needs_correction"] is False
    assert result["correction_status"] == "fallback"
    assert result["retry_count"] == 0


def test_corrective_query_node_rejects_wrong_tenant():
    service = Mock()
    response = make_service_result()
    response["tenant_id"] = "another-tenant"
    service.correct_query.return_value = response

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state())

    assert result["needs_correction"] is False
    assert result["correction_status"] == "fallback"
    assert result["retry_count"] == 0


def test_corrective_query_node_handles_service_exception():
    service = Mock()
    service.correct_query.side_effect = RuntimeError("LLM unavailable")

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state())

    assert result["needs_correction"] is False
    assert result["correction_status"] == "fallback"
    assert result["retry_count"] == 0


@pytest.mark.parametrize(
    "retry_count",
    [-1, True, "0"],
)
def test_corrective_query_node_rejects_invalid_retry_count(retry_count):
    service = Mock()

    node = create_corrective_query_node(
        query_rewrite_service=service,
    )

    result = node(make_state(retry_count=retry_count))

    assert result["needs_correction"] is False
    assert result["correction_status"] == "stopped"
    service.correct_query.assert_not_called()
