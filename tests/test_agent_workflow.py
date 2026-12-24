
"""Tests for the compiled LangGraph agent workflow."""

from unittest.mock import Mock

import pytest

from backend.agents.workflow import build_agent_workflow


TENANT_ID = "tenant-123"


def make_retrieval_response(query="What is the leave policy?"):
    """Create a valid retrieval response for one tenant."""

    return {
        "tenant_id": TENANT_ID,
        "original_query": query,
        "rewritten_query": query,
        "was_rewritten": False,
        "rewrite_status": "success",
        "top_k": 5,
        "candidate_limit": 15,
        "hybrid_candidate_count": 10,
        "rrf_candidate_count": 8,
        "mmr_result_count": 1,
        "final_result_count": 1,
        "results": [
            {
                "payload": {
                    "document_id": 10,
                    "chunk_id": 25,
                    "chunk_index": 2,
                    "tenant_id": TENANT_ID,
                    "text": "Employees receive annual leave.",
                },
                "score": 0.95,
            }
        ],
    }


def make_evaluation(is_sufficient=True):
    """Create a successful evaluator response."""

    return {
        "tenant_id": TENANT_ID,
        "relevance_score": 0.95 if is_sufficient else 0.25,
        "is_sufficient": is_sufficient,
        "reasoning": (
            "The retrieved context answers the question."
            if is_sufficient
            else "The retrieved context is missing important evidence."
        ),
        "evaluation_status": "success",
        "evaluated_chunks": 1,
    }


def make_answer():
    """Create a valid grounded answer."""

    return {
        "status": "answered",
        "answer": "Employees receive annual leave. [S1]",
        "citations": [
            {
                "source_id": "S1",
                "document_id": 10,
                "filename": "Company_Policy.pdf",
                "chunk_id": 25,
                "chunk_index": 2,
            }
        ],
    }


def make_workflow(
    retrieval_response=None,
    retrieval_error=None,
    evaluation_response=None,
    evaluation_error=None,
    query_rewrite_service=None,
    max_retries=1,
):
    """Build the workflow with mocked dependencies."""

    db = Mock()
    db.scalars.return_value.all.return_value = []

    pipeline = Mock()
    evaluation_service = Mock()
    answer_generation_service = Mock()

    if query_rewrite_service is None:
        query_rewrite_service = Mock()

    if retrieval_error:
        pipeline.search.side_effect = retrieval_error
    else:
        pipeline.search.return_value = (
            retrieval_response or make_retrieval_response()
        )

    if evaluation_error:
        evaluation_service.evaluate.side_effect = evaluation_error
    else:
        evaluation_service.evaluate.return_value = (
            evaluation_response or make_evaluation()
        )

    answer_generation_service.generate.return_value = make_answer()

    workflow = build_agent_workflow(
        db=db,
        pipeline=pipeline,
        evaluation_service=evaluation_service,
        top_k=5,
        answer_generation_service=answer_generation_service,
        query_rewrite_service=query_rewrite_service,
        max_retries=max_retries,
    )

    return (
        workflow,
        db,
        pipeline,
        evaluation_service,
        answer_generation_service,
    )


def make_state(question, permissions=None):
    """Create the initial state passed into LangGraph."""

    return {
        "question": question,
        "tenant_id": TENANT_ID,
        "permissions": (
            permissions
            if permissions is not None
            else ["chat:use", "documents:read"]
        ),
    }


def test_retrieval_workflow_executes_all_nodes():
    """A valid policy question should execute retrieval and generation."""

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow()

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["selected_agent"] == "retrieval"
    assert len(result["retrieval_results"]) == 1
    assert result["retrieval_evaluation"]["is_sufficient"] is True
    assert result["agent_output"]["status"] == "answered"
    assert result["agent_output"]["answer"] == (
        "Employees receive annual leave. [S1]"
    )
    assert result["error"] is None

    assert pipeline.search.call_count == 1
    assert evaluation_service.evaluate.call_count == 1
    assert answer_service.generate.call_count == 1


def test_document_request_executes_document_agent():
    """Document requests should execute the document agent."""

    (
        workflow,
        db,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow()

    result = workflow.invoke(make_state("Show my documents"))

    assert result["selected_agent"] == "document"
    assert result["agent_output"]["status"] == "success"
    assert result["agent_output"]["documents"] == []
    assert "not uploaded" in result["agent_output"]["message"].lower()

    pipeline.search.assert_not_called()
    evaluation_service.evaluate.assert_not_called()
    answer_service.generate.assert_not_called()
    db.scalars.assert_called_once()


def test_unsupported_question_skips_specialist_agents():
    """Unsupported questions should skip specialist agents."""

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow()

    result = workflow.invoke(make_state("Who won the cricket match?"))

    assert result["selected_agent"] == "unsupported"
    assert result["agent_output"]["status"] == "unsupported"

    pipeline.search.assert_not_called()
    evaluation_service.evaluate.assert_not_called()
    answer_service.generate.assert_not_called()


def test_retrieval_failure_skips_evaluation_and_generation():
    """Generation must not run when retrieval fails."""

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        retrieval_error=RuntimeError("Database unavailable")
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["error"] == "Advanced retrieval execution failed."
    assert result["agent_output"]["status"] == "error"

    pipeline.search.assert_called_once()
    evaluation_service.evaluate.assert_not_called()
    answer_service.generate.assert_not_called()


def test_insufficient_context_uses_safe_fallback_when_correction_fails():
    """Failed correction must not trigger another retrieval attempt."""

    query_service = Mock()
    query_service.correct_query.return_value = {
        "tenant_id": TENANT_ID,
        "corrected_query": "What is the company leave policy?",
        "correction_status": "fallback",
        "was_corrected": False,
    }

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        evaluation_response=make_evaluation(False),
        query_rewrite_service=query_service,
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["agent_output"]["status"] == "insufficient_context"
    assert pipeline.search.call_count == 1
    assert evaluation_service.evaluate.call_count == 1
    assert query_service.correct_query.call_count == 1
    answer_service.generate.assert_not_called()


def test_successful_corrective_retrieval_runs_second_attempt():
    """A corrected query should trigger another retrieval attempt."""

    query_service = Mock()
    query_service.correct_query.return_value = {
        "original_query": "What is the company leave policy?",
        "corrected_query": (
            "Company employee annual leave entitlement and policy rules"
        ),
        "tenant_id": TENANT_ID,
        "was_corrected": True,
        "correction_status": "success",
    }

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        query_rewrite_service=query_service,
    )

    pipeline.search.side_effect = [
        make_retrieval_response(),
        make_retrieval_response(
            "Company employee annual leave entitlement and policy rules"
        ),
    ]

    evaluation_service.evaluate.side_effect = [
        make_evaluation(False),
        make_evaluation(True),
    ]

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["retry_count"] == 1
    assert result["max_retries"] == 1
    assert result["current_query"] == (
        "Company employee annual leave entitlement and policy rules"
    )
    assert result["original_question"] == (
        "What is the company leave policy?"
    )

    assert pipeline.search.call_count == 2
    assert evaluation_service.evaluate.call_count == 2
    assert query_service.correct_query.call_count == 1
    assert answer_service.generate.call_count == 1

    # Both evaluations must use the original user question.
    for call in evaluation_service.evaluate.call_args_list:
        assert call.args[0] == "What is the company leave policy?"

    # The second retrieval must use the corrected search query.
    second_search_call = pipeline.search.call_args_list[1]
    assert second_search_call.args[1] == (
        "Company employee annual leave entitlement and policy rules"
    )

    assert result["agent_output"]["status"] == "answered"


def test_insufficient_context_after_retry_stops_safely():
    """The workflow must stop after the configured retry limit."""

    query_service = Mock()
    query_service.correct_query.return_value = {
        "tenant_id": TENANT_ID,
        "corrected_query": "Improved company leave policy search",
        "correction_status": "success",
        "was_corrected": True,
    }

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        query_rewrite_service=query_service,
        max_retries=1,
    )

    pipeline.search.side_effect = [
        make_retrieval_response(),
        make_retrieval_response("Improved company leave policy search"),
    ]

    evaluation_service.evaluate.side_effect = [
        make_evaluation(False),
        make_evaluation(False),
    ]

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["retry_count"] == 1
    assert result["needs_correction"] is False
    assert result["agent_output"]["status"] == "insufficient_context"

    assert pipeline.search.call_count == 2
    assert evaluation_service.evaluate.call_count == 2
    assert query_service.correct_query.call_count == 1
    answer_service.generate.assert_not_called()


def test_zero_max_retries_disables_corrective_retrieval():
    """A zero retry limit should stop after the first evaluation."""

    query_service = Mock()

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        query_rewrite_service=query_service,
        max_retries=0,
        evaluation_response=make_evaluation(False),
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["max_retries"] == 0
    assert result["retry_count"] == 0
    assert result["agent_output"]["status"] == "insufficient_context"

    pipeline.search.assert_called_once()
    evaluation_service.evaluate.assert_called_once()
    query_service.correct_query.assert_not_called()
    answer_service.generate.assert_not_called()


def test_evaluation_fallback_skips_correction():
    """An evaluator fallback must never trigger corrective retrieval."""

    query_service = Mock()

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        query_rewrite_service=query_service,
        evaluation_response={
            "tenant_id": TENANT_ID,
            "relevance_score": 0.0,
            "is_sufficient": False,
            "reasoning": "Evaluation could not be completed.",
            "evaluation_status": "fallback",
            "evaluated_chunks": 1,
        },
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["agent_output"]["status"] == "insufficient_context"

    pipeline.search.assert_called_once()
    evaluation_service.evaluate.assert_called_once()
    query_service.correct_query.assert_not_called()
    answer_service.generate.assert_not_called()


def test_evaluation_exception_skips_correction():
    """An evaluation exception must stop the corrective loop."""

    query_service = Mock()

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(
        query_rewrite_service=query_service,
        evaluation_error=RuntimeError("Evaluation failed"),
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["agent_output"]["status"] == "insufficient_context"
    assert result["error"] == "Retrieval evaluation execution failed."

    pipeline.search.assert_called_once()
    evaluation_service.evaluate.assert_called_once()
    query_service.correct_query.assert_not_called()
    answer_service.generate.assert_not_called()


def test_second_retrieval_failure_stops_workflow():
    """A failure during corrective retrieval must stop safely."""

    query_service = Mock()
    query_service.correct_query.return_value = {
        "tenant_id": TENANT_ID,
        "corrected_query": "Improved leave policy search",
        "correction_status": "success",
    }

    (
        workflow,
        _,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow(query_rewrite_service=query_service)

    pipeline.search.side_effect = [
        make_retrieval_response(),
        RuntimeError("Second retrieval failed"),
    ]

    evaluation_service.evaluate.return_value = make_evaluation(False)

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["error"] == "Advanced retrieval execution failed."
    assert result["agent_output"]["status"] == "error"

    assert pipeline.search.call_count == 2
    assert evaluation_service.evaluate.call_count == 1
    answer_service.generate.assert_not_called()


def test_answer_generation_failure_returns_error():
    """A generation failure should produce a controlled workflow error."""

    (
        workflow,
        _,
        _,
        _,
        answer_service,
    ) = make_workflow()

    answer_service.generate.side_effect = RuntimeError(
        "Generation service unavailable"
    )

    result = workflow.invoke(
        make_state("What is the company leave policy?")
    )

    assert result["error"] == "Grounded answer generation failed."
    assert result["agent_output"]["status"] == "error"


def test_workflow_rejects_invalid_top_k():
    """Workflow must reject an invalid retrieval limit."""

    with pytest.raises(
        ValueError,
        match="top_k must be a positive integer",
    ):
        build_agent_workflow(
            db=Mock(),
            pipeline=Mock(),
            evaluation_service=Mock(),
            top_k=0,
            answer_generation_service=Mock(),
            query_rewrite_service=Mock(),
        )


@pytest.mark.parametrize("max_retries", [-1, True, "1", 1.5])
def test_workflow_rejects_invalid_max_retries(max_retries):
    """Workflow must validate the maximum retry configuration."""

    with pytest.raises(
        ValueError,
        match="max_retries must be a non-negative integer",
    ):
        build_agent_workflow(
            db=Mock(),
            pipeline=Mock(),
            evaluation_service=Mock(),
            answer_generation_service=Mock(),
            query_rewrite_service=Mock(),
            max_retries=max_retries,
        )


def test_document_request_without_permission_is_denied():
    """Document listing must respect user permissions."""

    (
        workflow,
        db,
        pipeline,
        evaluation_service,
        answer_service,
    ) = make_workflow()

    result = workflow.invoke(
        make_state("Show my documents", permissions=["chat:use"])
    )

    assert result["selected_agent"] == "document"
    assert result["agent_output"]["status"] == "permission_denied"
    assert result["agent_output"]["documents"] == []

    db.scalars.assert_not_called()
    pipeline.search.assert_not_called()
    evaluation_service.evaluate.assert_not_called()
    answer_service.generate.assert_not_called()
