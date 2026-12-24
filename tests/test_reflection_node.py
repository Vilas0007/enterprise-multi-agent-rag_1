
import pytest

from backend.agents.reflection_node import reflection_node


def make_state(
    evaluation=None,
    retry_count=0,
    max_retries=1,
    error=None,
):
    """Create a minimal state for Reflection Node tests."""

    return {
        "question": "What is the company confidentiality policy?",
        "tenant_id": "tenant-123",
        "retrieval_evaluation": evaluation,
        "retry_count": retry_count,
        "max_retries": max_retries,
        "error": error,
    }


def test_reflection_accepts_sufficient_context():
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": True,
            "score": 0.95,
            "reasoning": "Relevant context was retrieved.",
        }
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert result["retry_count"] == 0
    assert result["max_retries"] == 1
    assert "sufficient" in result["correction_reason"].lower()


def test_reflection_requests_correction_for_insufficient_context():
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": False,
            "score": 0.25,
            "reasoning": "The retrieved context is incomplete.",
        }
    )

    result = reflection_node(state)

    assert result["needs_correction"] is True
    assert result["retry_count"] == 0
    assert result["max_retries"] == 1
    assert "another retrieval" in result["correction_reason"].lower()


def test_reflection_requests_correction_when_no_results():
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": False,
            "score": 0.0,
            "reasoning": "No relevant chunks were retrieved.",
        }
    )

    result = reflection_node(state)

    assert result["needs_correction"] is True


def test_reflection_stops_when_retry_limit_is_reached():
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": False,
            "score": 0.30,
            "reasoning": "Context is insufficient.",
        },
        retry_count=1,
        max_retries=1,
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "maximum" in result["correction_reason"].lower()


def test_reflection_stops_when_evaluation_falls_back():
    state = make_state(
        evaluation={
            "evaluation_status": "fallback",
            "is_sufficient": False,
            "score": 0.0,
            "reasoning": "Evaluation could not be completed.",
        }
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "not successful" in result["correction_reason"].lower()


def test_reflection_stops_when_evaluation_execution_failed():
    state = make_state(
        evaluation=None,
        error="Retrieval evaluation execution failed.",
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "error" in result["correction_reason"].lower()


def test_reflection_stops_when_evaluation_is_missing():
    state = make_state(evaluation=None)

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "missing or invalid" in result["correction_reason"].lower()


def test_reflection_stops_when_sufficiency_value_is_invalid():
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": "yes",
        }
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "valid sufficiency" in result["correction_reason"].lower()


@pytest.mark.parametrize(
    "retry_count",
    [-1, True, "0", 1.5],
)
def test_reflection_rejects_invalid_retry_count(retry_count):
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": False,
        },
        retry_count=retry_count,
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "invalid retry count" in result["correction_reason"].lower()


@pytest.mark.parametrize(
    "max_retries",
    [-1, True, "1", 1.5],
)
def test_reflection_rejects_invalid_max_retries(max_retries):
    state = make_state(
        evaluation={
            "evaluation_status": "success",
            "is_sufficient": False,
        },
        max_retries=max_retries,
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "invalid maximum retry" in result["correction_reason"].lower()


def test_reflection_supports_status_key():
    state = make_state(
        evaluation={
            "status": "success",
            "is_sufficient": True,
        }
    )

    result = reflection_node(state)

    assert result["needs_correction"] is False
    assert "sufficient" in result["correction_reason"].lower()
