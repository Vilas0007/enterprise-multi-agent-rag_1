import pytest

from backend.services.retrieval_service import RetrievalService


class FakeEmbeddingService:
    """Return a predictable query vector."""

    def __init__(self):
        self.received_query = None

    def embed_query(self, query: str) -> list[float]:
        self.received_query = query
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    """Return predictable search results."""

    def __init__(self):
        self.received_arguments = None
        self.results = [
            {
                "id": "point-1",
                "score": 0.95,
                "payload": {
                    "document_id": 10,
                    "chunk_id": 101,
                    "chunk_index": 0,
                    "tenant_id": "tenant_a",
                    "text": "FastAPI is a Python web framework.",
                },
            },
            {
                "id": "point-2",
                "score": 0.87,
                "payload": {
                    "document_id": 10,
                    "chunk_id": 102,
                    "chunk_index": 1,
                    "tenant_id": "tenant_a",
                    "text": "Qdrant stores vector embeddings.",
                },
            },
        ]

    def search(self, **kwargs) -> list[dict]:
        self.received_arguments = kwargs
        return self.results[: kwargs["limit"]]


@pytest.fixture
def retrieval_dependencies():
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()

    service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return service, embedding_service, vector_store


def test_search_returns_relevant_chunks(retrieval_dependencies):
    service, embedding_service, vector_store = retrieval_dependencies

    result = service.search(
        "What is FastAPI?",
        tenant_id="tenant_a",
        top_k=5,
    )

    assert result["query"] == "What is FastAPI?"
    assert result["tenant_id"] == "tenant_a"
    assert result["result_count"] == 2

    assert result["results"][0]["payload"]["text"] == (
        "FastAPI is a Python web framework."
    )

    assert embedding_service.received_query == "What is FastAPI?"
    assert vector_store.received_arguments["tenant_id"] == "tenant_a"
    assert vector_store.received_arguments["limit"] == 5


def test_search_respects_top_k(retrieval_dependencies):
    service, _, _ = retrieval_dependencies

    result = service.search(
        "Explain vector databases",
        tenant_id="tenant_a",
        top_k=1,
    )

    assert result["result_count"] == 1


def test_search_rejects_empty_query(retrieval_dependencies):
    service, _, _ = retrieval_dependencies

    with pytest.raises(ValueError, match="query cannot be empty"):
        service.search(
            "   ",
            tenant_id="tenant_a",
        )


def test_search_rejects_empty_tenant(retrieval_dependencies):
    service, _, _ = retrieval_dependencies

    with pytest.raises(ValueError, match="tenant_id cannot be empty"):
        service.search(
            "What is FastAPI?",
            tenant_id=" ",
        )


def test_search_rejects_invalid_top_k(retrieval_dependencies):
    service, _, _ = retrieval_dependencies

    with pytest.raises(ValueError, match="top_k"):
        service.search(
            "What is FastAPI?",
            tenant_id="tenant_a",
            top_k=0,
        )


def test_search_returns_empty_results_when_no_match(retrieval_dependencies):
    service, _, vector_store = retrieval_dependencies
    vector_store.results = []

    result = service.search(
        "Something not found",
        tenant_id="tenant_a",
    )

    assert result["result_count"] == 0
    assert result["results"] == []
