"""Tests for the LangGraph retrieval execution node."""

from unittest.mock import Mock

from backend.agents.retrieval_node import create_retrieval_node


def make_pipeline(response=None, error=None):
    """Create a fake retrieval pipeline."""

    pipeline = Mock()

    if error:
        pipeline.search.side_effect = error
    else:
        pipeline.search.return_value = response

    return pipeline


def make_state():
    return {
        "question": "What is the company leave policy?",
        "tenant_id": "tenant-123",
    }


def test_retrieval_node_returns_results():
    """The node should return chunks and retrieval metadata."""

    response = {
        "tenant_id": "tenant-123",
        "original_query": "What is the company leave policy?",
        "rewritten_query": "Company employee leave policy",
        "was_rewritten": True,
        "rewrite_status": "success",
        "top_k": 5,
        "candidate_limit": 15,
        "hybrid_candidate_count": 10,
        "rrf_candidate_count": 8,
        "mmr_result_count": 5,
        "final_result_count": 2,
        "results": [
            {
                "payload": {
                    "chunk_id": "chunk-1",
                    "text": "Employees receive annual leave.",
                },
                "score": 0.95,
            }
        ],
    }

    pipeline = make_pipeline(response=response)
    db = Mock()

    node = create_retrieval_node(
        db=db,
        pipeline=pipeline,
        top_k=5,
    )

    result = node(make_state())

    assert len(result["retrieval_results"]) == 1
    assert result["retrieval_results"][0]["score"] == 0.95
    assert result["retrieval_metadata"]["was_rewritten"] is True
    assert result["error"] is None

    pipeline.search.assert_called_once_with(
        db,
        "What is the company leave policy?",
        tenant_id="tenant-123",
        top_k=5,
    )


def test_retrieval_node_handles_empty_question():
    """The node should reject an empty question."""

    pipeline = Mock()
    node = create_retrieval_node(
        db=Mock(),
        pipeline=pipeline,
    )

    state = make_state()
    state["question"] = "   "

    result = node(state)

    assert result["retrieval_results"] == []
    assert result["error"] == ("The retrieval question cannot be empty.")
    pipeline.search.assert_not_called()


def test_retrieval_node_handles_missing_tenant():
    """The node should reject a missing tenant ID."""

    pipeline = Mock()
    node = create_retrieval_node(
        db=Mock(),
        pipeline=pipeline,
    )

    state = make_state()
    state["tenant_id"] = " "

    result = node(state)

    assert result["retrieval_results"] == []
    assert result["error"] == "Tenant ID is required for retrieval."
    pipeline.search.assert_not_called()


def test_retrieval_node_rejects_wrong_tenant_response():
    """The node must not return another tenant's results."""

    pipeline = make_pipeline(
        response={
            "tenant_id": "another-tenant",
            "results": [{"score": 0.99}],
        }
    )

    node = create_retrieval_node(
        db=Mock(),
        pipeline=pipeline,
    )

    result = node(make_state())

    assert result["retrieval_results"] == []
    assert result["error"] == ("Retrieval returned an invalid tenant.")


def test_retrieval_node_handles_pipeline_exception():
    """Pipeline failures should be returned as graph state errors."""

    pipeline = make_pipeline(error=RuntimeError("Database connection failed"))

    node = create_retrieval_node(
        db=Mock(),
        pipeline=pipeline,
    )

    result = node(make_state())

    assert result["retrieval_results"] == []
    assert result["retrieval_metadata"] == {}
    assert result["error"] == ("Advanced retrieval execution failed.")


def test_retrieval_node_rejects_invalid_results():
    """The node should reject malformed pipeline results."""

    pipeline = make_pipeline(
        response={
            "tenant_id": "tenant-123",
            "results": None,
        }
    )

    node = create_retrieval_node(
        db=Mock(),
        pipeline=pipeline,
    )

    result = node(make_state())

    assert result["retrieval_results"] == []
    assert result["error"] == ("Advanced retrieval execution failed.")


def test_retrieval_node_requires_positive_top_k():
    """The node should reject an invalid top_k configuration."""

    try:
        create_retrieval_node(
            db=Mock(),
            pipeline=Mock(),
            top_k=0,
        )
    except ValueError as error:
        assert str(error) == "top_k must be greater than zero."
    else:
        raise AssertionError("Expected ValueError.")
