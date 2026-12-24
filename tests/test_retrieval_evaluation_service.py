"""Tests for the retrieval evaluation service."""

import json
from unittest.mock import Mock

import pytest

from backend.services.retrieval_evaluation_service import (
    RetrievalEvaluationService,
)


def make_response(content: str) -> Mock:
    response = Mock()
    response.content = content
    return response


def make_results(tenant_id="tenant-123"):
    return [
        {
            "score": 0.95,
            "payload": {
                "tenant_id": tenant_id,
                "text": "Employees receive 20 days of annual leave.",
            },
        }
    ]


def make_valid_response():
    return json.dumps(
        {
            "relevance_score": 0.95,
            "is_sufficient": True,
            "reasoning": "The document directly explains annual leave.",
        }
    )


def test_evaluate_returns_successful_result():
    llm = Mock()
    llm.invoke.return_value = make_response(make_valid_response())

    service = RetrievalEvaluationService(llm=llm)

    result = service.evaluate(
        "How many annual leave days do employees receive?",
        make_results(),
        tenant_id="tenant-123",
    )

    assert result["evaluation_status"] == "success"
    assert result["relevance_score"] == 0.95
    assert result["is_sufficient"] is True
    assert result["evaluated_chunks"] == 1
    assert result["tenant_id"] == "tenant-123"
    llm.invoke.assert_called_once()


def test_evaluate_handles_empty_results_without_calling_llm():
    llm = Mock()
    service = RetrievalEvaluationService(llm=llm)

    result = service.evaluate(
        "Explain annual leave",
        [],
        tenant_id="tenant-123",
    )

    assert result["evaluation_status"] == "no_results"
    assert result["relevance_score"] == 0.0
    assert result["is_sufficient"] is False
    assert result["evaluated_chunks"] == 0
    llm.invoke.assert_not_called()


def test_evaluate_falls_back_when_llm_fails():
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("LLM unavailable")

    service = RetrievalEvaluationService(llm=llm)

    result = service.evaluate(
        "Explain annual leave",
        make_results(),
        tenant_id="tenant-123",
    )

    assert result["evaluation_status"] == "fallback"
    assert result["is_sufficient"] is False
    assert result["relevance_score"] == 0.0


def test_evaluate_falls_back_when_llm_returns_invalid_json():
    llm = Mock()
    llm.invoke.return_value = make_response("not valid JSON")

    service = RetrievalEvaluationService(llm=llm)

    result = service.evaluate(
        "Explain annual leave",
        make_results(),
        tenant_id="tenant-123",
    )

    assert result["evaluation_status"] == "fallback"


@pytest.mark.parametrize(
    "content",
    [
        '{"relevance_score": 1.5, "is_sufficient": true, "reasoning": "Invalid score"}',
        '{"relevance_score": "high", "is_sufficient": true, "reasoning": "Invalid type"}',
        '{"relevance_score": 0.8, "is_sufficient": "yes", "reasoning": "Invalid boolean"}',
        '{"relevance_score": 0.8, "is_sufficient": true, "reasoning": ""}',
        "[]",
    ],
)
def test_evaluate_falls_back_for_invalid_response(content):
    llm = Mock()
    llm.invoke.return_value = make_response(content)

    service = RetrievalEvaluationService(llm=llm)

    result = service.evaluate(
        "Explain annual leave",
        make_results(),
        tenant_id="tenant-123",
    )

    assert result["evaluation_status"] == "fallback"


def test_evaluate_rejects_empty_question():
    service = RetrievalEvaluationService(llm=Mock())

    with pytest.raises(ValueError, match="Question"):
        service.evaluate(
            "",
            make_results(),
            tenant_id="tenant-123",
        )


def test_evaluate_rejects_empty_tenant():
    service = RetrievalEvaluationService(llm=Mock())

    with pytest.raises(ValueError, match="tenant_id"):
        service.evaluate(
            "Explain annual leave",
            make_results(),
            tenant_id=" ",
        )


def test_evaluate_rejects_wrong_tenant_chunk():
    service = RetrievalEvaluationService(llm=Mock())

    with pytest.raises(ValueError, match="invalid tenant"):
        service.evaluate(
            "Explain annual leave",
            make_results(tenant_id="another-tenant"),
            tenant_id="tenant-123",
        )


def test_evaluate_rejects_chunk_without_tenant():
    service = RetrievalEvaluationService(llm=Mock())

    results = [
        {
            "payload": {
                "text": "Employees receive annual leave.",
            }
        }
    ]

    with pytest.raises(ValueError, match="invalid tenant"):
        service.evaluate(
            "Explain annual leave",
            results,
            tenant_id="tenant-123",
        )


def test_evaluate_rejects_chunk_without_text():
    service = RetrievalEvaluationService(llm=Mock())

    results = [
        {
            "payload": {
                "tenant_id": "tenant-123",
                "text": " ",
            }
        }
    ]

    with pytest.raises(ValueError, match="valid text"):
        service.evaluate(
            "Explain annual leave",
            results,
            tenant_id="tenant-123",
        )


def test_evaluate_limits_number_of_chunks():
    llm = Mock()
    llm.invoke.return_value = make_response(make_valid_response())

    service = RetrievalEvaluationService(llm=llm)

    results = make_results() * 8

    result = service.evaluate(
        "Explain annual leave",
        results,
        tenant_id="tenant-123",
    )

    assert result["evaluated_chunks"] == 5


def test_evaluate_rejects_non_list_results():
    service = RetrievalEvaluationService(llm=Mock())

    with pytest.raises(ValueError, match="must be a list"):
        service.evaluate(
            "Explain annual leave",
            None,
            tenant_id="tenant-123",
        )
