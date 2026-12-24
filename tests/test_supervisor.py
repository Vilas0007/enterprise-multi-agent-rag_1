
import pytest

from backend.agents.supervisor import classify_question


@pytest.mark.parametrize(
    "question",
    [
        "Show my documents",
        "List documents",
        "Search documents for policy",
        "Find document named company_policy",
        "Show document ID 12",
        "Show document 12 details",
        "Upload a document",
    ],
)
def test_supervisor_routes_document_requests(question):
    agent, reason = classify_question(question)

    assert agent == "document"
    assert reason


@pytest.mark.parametrize(
    "question",
    [
        "Explain the company confidentiality policy",
        "What are the company security rules?",
        "Summarize the HR policy",
    ],
)
def test_supervisor_routes_content_questions_to_retrieval(question):
    agent, reason = classify_question(question)

    assert agent == "retrieval"
    assert reason


def test_supervisor_routes_empty_question_to_unsupported():
    agent, reason = classify_question("")

    assert agent == "unsupported"
    assert reason


def test_supervisor_routes_unknown_request_to_unsupported():
    agent, reason = classify_question("Tell me a joke")

    assert agent == "unsupported"
    assert reason
