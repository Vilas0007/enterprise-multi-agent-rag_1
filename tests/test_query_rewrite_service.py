
from unittest.mock import Mock

import pytest

from backend.services.query_rewrite_service import QueryRewriteService


def make_response(content: str) -> Mock:
    response = Mock()
    response.content = content
    return response


def test_rewrite_returns_improved_query():
    llm = Mock()
    llm.invoke.return_value = make_response(
        "What causes a machine learning model to produce inaccurate predictions?"
    )

    service = QueryRewriteService(llm=llm)

    result = service.rewrite(
        "ML model not working",
        tenant_id="tenant-1",
    )

    assert result["original_query"] == "ML model not working"
    assert result["was_rewritten"] is True
    assert result["rewrite_status"] == "success"


def test_rewrite_preserves_original_query():
    llm = Mock()
    llm.invoke.return_value = make_response(
        "Explain machine learning model prediction errors."
    )

    service = QueryRewriteService(llm=llm)

    result = service.rewrite(
        "ML model errors",
        tenant_id="tenant-1",
    )

    assert result["original_query"] == "ML model errors"


def test_rewrite_falls_back_when_llm_fails():
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("LLM unavailable")

    service = QueryRewriteService(llm=llm)

    result = service.rewrite(
        "ML model errors",
        tenant_id="tenant-1",
    )

    assert result["rewritten_query"] == "ML model errors"
    assert result["rewrite_status"] == "fallback"
    assert result["was_rewritten"] is False


def test_rewrite_falls_back_when_llm_returns_empty_response():
    llm = Mock()
    llm.invoke.return_value = make_response("  ")

    service = QueryRewriteService(llm=llm)

    result = service.rewrite(
        "Explain neural networks",
        tenant_id="tenant-1",
    )

    assert result["rewritten_query"] == "Explain neural networks"
    assert result["rewrite_status"] == "fallback"


def test_rewrite_rejects_empty_query():
    service = QueryRewriteService(llm=Mock())

    with pytest.raises(ValueError, match="Query"):
        service.rewrite("", tenant_id="tenant-1")


def test_rewrite_rejects_empty_tenant():
    service = QueryRewriteService(llm=Mock())

    with pytest.raises(ValueError, match="tenant_id"):
        service.rewrite("Explain RAG", tenant_id=" ")


def test_rewrite_falls_back_when_response_is_not_string():
    llm = Mock()
    response = Mock()
    response.content = ["unexpected", "content"]
    llm.invoke.return_value = response

    service = QueryRewriteService(llm=llm)

    result = service.rewrite(
        "Explain RAG",
        tenant_id="tenant-1",
    )

    assert result["rewritten_query"] == "Explain RAG"
    assert result["rewrite_status"] == "fallback"


def test_rewrite_falls_back_when_response_is_too_long():
    llm = Mock()
    llm.invoke.return_value = make_response("A" * 1001)

    service = QueryRewriteService(llm=llm)

    result = service.rewrite(
        "Explain RAG",
        tenant_id="tenant-1",
    )

    assert result["rewritten_query"] == "Explain RAG"
    assert result["rewrite_status"] == "fallback"


# --------------------------------------------------
# Corrective query generation tests
# --------------------------------------------------


def test_correct_query_generates_improved_search_query():
    llm = Mock()
    llm.invoke.return_value = make_response(
        "Company data security policy confidentiality requirements "
        "and information protection procedures"
    )

    service = QueryRewriteService(llm=llm)

    result = service.correct_query(
        "What is the company data security policy?",
        "Retrieved context is missing confidentiality requirements.",
        tenant_id="tenant-1",
    )

    assert result["original_query"] == (
        "What is the company data security policy?"
    )
    assert "confidentiality" in result["corrected_query"]
    assert result["tenant_id"] == "tenant-1"
    assert result["was_corrected"] is True
    assert result["correction_status"] == "success"


def test_correct_query_includes_evaluator_feedback_in_prompt():
    llm = Mock()
    llm.invoke.return_value = make_response(
        "Company data protection policy and confidentiality rules"
    )

    service = QueryRewriteService(llm=llm)

    service.correct_query(
        "Explain company security",
        "Missing data retention and confidentiality evidence.",
        tenant_id="tenant-1",
    )

    messages = llm.invoke.call_args.args[0]

    assert "Missing data retention" in messages[1].content
    assert "Explain company security" in messages[1].content


def test_correct_query_falls_back_when_llm_fails():
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("LLM unavailable")

    service = QueryRewriteService(llm=llm)

    result = service.correct_query(
        "Explain company security",
        "Missing confidentiality evidence.",
        tenant_id="tenant-1",
    )

    assert result["corrected_query"] == "Explain company security"
    assert result["correction_status"] == "fallback"
    assert result["was_corrected"] is False


def test_correct_query_falls_back_when_response_is_empty():
    llm = Mock()
    llm.invoke.return_value = make_response(" ")

    service = QueryRewriteService(llm=llm)

    result = service.correct_query(
        "Explain company security",
        "Missing evidence.",
        tenant_id="tenant-1",
    )

    assert result["correction_status"] == "fallback"
    assert result["corrected_query"] == "Explain company security"


def test_correct_query_falls_back_when_response_is_not_string():
    llm = Mock()
    response = Mock()
    response.content = ["unexpected"]
    llm.invoke.return_value = response

    service = QueryRewriteService(llm=llm)

    result = service.correct_query(
        "Explain RAG",
        "Missing vector retrieval evidence.",
        tenant_id="tenant-1",
    )

    assert result["correction_status"] == "fallback"


def test_correct_query_falls_back_when_response_is_too_long():
    llm = Mock()
    llm.invoke.return_value = make_response("A" * 1001)

    service = QueryRewriteService(llm=llm)

    result = service.correct_query(
        "Explain RAG",
        "Missing evidence.",
        tenant_id="tenant-1",
    )

    assert result["correction_status"] == "fallback"


def test_correct_query_rejects_empty_query():
    service = QueryRewriteService(llm=Mock())

    with pytest.raises(ValueError, match="Query"):
        service.correct_query(
            "",
            "Missing evidence.",
            tenant_id="tenant-1",
        )


def test_correct_query_rejects_empty_correction_reason():
    service = QueryRewriteService(llm=Mock())

    with pytest.raises(ValueError, match="Correction reason"):
        service.correct_query(
            "Explain RAG",
            " ",
            tenant_id="tenant-1",
        )


def test_correct_query_rejects_empty_tenant():
    service = QueryRewriteService(llm=Mock())

    with pytest.raises(ValueError, match="tenant_id"):
        service.correct_query(
            "Explain RAG",
            "Missing evidence.",
            tenant_id=" ",
        )
