
from unittest.mock import Mock

from backend.agents.answer_generation_node import (
    create_answer_generation_node,
)


TENANT_ID = "tenant-123"


def make_state():
    return {
        "question": "What is the leave policy?",
        "tenant_id": TENANT_ID,
        "retrieval_results": [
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
        "retrieval_metadata": {
            "final_result_count": 1,
        },
        "retrieval_evaluation": {
            "tenant_id": TENANT_ID,
            "is_sufficient": True,
            "evaluation_status": "success",
        },
        "conversation_history": [],
        "conversation_summary": "",
    }


def test_answer_generation_node_returns_answer_and_citations():
    db = Mock()
    service = Mock()

    service.generate.return_value = {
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

    node = create_answer_generation_node(db, service)

    result = node(make_state())

    assert result["agent_output"]["status"] == "answered"
    assert "annual leave" in result["agent_output"]["message"]
    assert result["agent_output"]["citations"][0]["source_id"] == "S1"
    assert result["error"] is None

    service.generate.assert_called_once()


def test_answer_generation_node_skips_insufficient_context():
    db = Mock()
    service = Mock()

    node = create_answer_generation_node(db, service)

    state = make_state()
    state["retrieval_evaluation"]["is_sufficient"] = False

    result = node(state)

    assert "error" in result
    service.generate.assert_not_called()


def test_answer_generation_node_skips_evaluation_fallback():
    db = Mock()
    service = Mock()

    node = create_answer_generation_node(db, service)

    state = make_state()
    state["retrieval_evaluation"]["evaluation_status"] = "fallback"

    result = node(state)

    assert "error" in result
    service.generate.assert_not_called()


def test_answer_generation_node_handles_service_failure():
    db = Mock()
    service = Mock()
    service.generate.side_effect = RuntimeError("LLM unavailable")

    node = create_answer_generation_node(db, service)

    result = node(make_state())

    assert result["error"] == "Grounded answer generation failed."
    assert "agent_output" not in result


def test_answer_generation_node_passes_conversation_history():
    db = Mock()
    service = Mock()

    service.generate.return_value = {
        "status": "answered",
        "answer": "Employees receive 20 days. [S1]",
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

    node = create_answer_generation_node(db, service)

    state = make_state()

    state["conversation_history"] = [
        {
            "role": "user",
            "content": "What is the annual leave policy?",
        },
        {
            "role": "assistant",
            "content": "Employees receive annual leave.",
        },
    ]

    state["conversation_summary"] = "The user is asking about annual leave."

    result = node(state)

    assert result["agent_output"]["status"] == "answered"

    service.generate.assert_called_once_with(
        db,
        state["question"],
        tenant_id=TENANT_ID,
        retrieval_results=state["retrieval_results"],
        conversation_history=state["conversation_history"],
        conversation_summary=state["conversation_summary"],
    )
