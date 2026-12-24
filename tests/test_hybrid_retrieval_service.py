import pytest

from backend.services.hybrid_retrieval_service import (
    HybridRetrievalService,
)


class FakeRetrievalService:
    def __init__(self):
        self.received_arguments = None

    def search(self, query, **kwargs):
        self.received_arguments = {
            "query": query,
            **kwargs,
        }

        return {
            "results": [
                {
                    "id": "point-101",
                    "score": 0.95,
                    "payload": {
                        "chunk_id": 101,
                        "document_id": 10,
                        "tenant_id": "tenant_a",
                        "text": "FastAPI is a Python framework.",
                    },
                },
                {
                    "id": "point-102",
                    "score": 0.85,
                    "payload": {
                        "chunk_id": 102,
                        "document_id": 10,
                        "tenant_id": "tenant_a",
                        "text": "Qdrant is a vector database.",
                    },
                },
            ]
        }


class FakeBM25Service:
    def __init__(self):
        self.received_arguments = None

    def search(self, db, query, **kwargs):
        self.received_arguments = {
            "db": db,
            "query": query,
            **kwargs,
        }

        return [
            {
                "id": "chunk-101",
                "score": 3.5,
                "payload": {
                    "chunk_id": 101,
                    "document_id": 10,
                    "tenant_id": "tenant_a",
                    "text": "FastAPI is a Python framework.",
                },
            },
            {
                "id": "chunk-103",
                "score": 2.8,
                "payload": {
                    "chunk_id": 103,
                    "document_id": 11,
                    "tenant_id": "tenant_a",
                    "text": "FastAPI supports API development.",
                },
            },
        ]


@pytest.fixture
def hybrid_dependencies():
    vector_service = FakeRetrievalService()
    bm25_service = FakeBM25Service()

    service = HybridRetrievalService(
        retrieval_service=vector_service,
        bm25_service=bm25_service,
    )

    return service, vector_service, bm25_service


def test_hybrid_search_combines_both_search_methods(
    hybrid_dependencies,
):
    service, _, _ = hybrid_dependencies

    result = service.search(
        db=None,
        query="FastAPI Python",
        tenant_id="tenant_a",
        top_k=5,
    )

    assert result["vector_result_count"] == 2
    assert result["keyword_result_count"] == 2
    assert result["candidate_count"] == 3


def test_hybrid_search_merges_duplicate_chunks(
    hybrid_dependencies,
):
    service, _, _ = hybrid_dependencies

    result = service.search(
        db=None,
        query="FastAPI Python",
        tenant_id="tenant_a",
    )

    chunk_101 = next(
        item for item in result["candidates"] if item["payload"]["chunk_id"] == 101
    )

    assert chunk_101["vector_score"] == 0.95
    assert chunk_101["keyword_score"] == 3.5

    assert chunk_101["retrieval_sources"] == [
        "vector",
        "keyword",
    ]


def test_hybrid_search_keeps_keyword_only_chunks(
    hybrid_dependencies,
):
    service, _, _ = hybrid_dependencies

    result = service.search(
        db=None,
        query="FastAPI",
        tenant_id="tenant_a",
    )

    chunk_103 = next(
        item for item in result["candidates"] if item["payload"]["chunk_id"] == 103
    )

    assert chunk_103["vector_score"] is None
    assert chunk_103["keyword_score"] == 2.8


def test_hybrid_search_uses_tenant_filter(
    hybrid_dependencies,
):
    service, vector_service, bm25_service = hybrid_dependencies

    service.search(
        db=None,
        query="FastAPI",
        tenant_id="tenant_a",
    )

    assert vector_service.received_arguments["tenant_id"] == "tenant_a"
    assert bm25_service.received_arguments["tenant_id"] == "tenant_a"


def test_hybrid_search_respects_candidate_multiplier(
    hybrid_dependencies,
):
    service, vector_service, bm25_service = hybrid_dependencies

    service.search(
        db=None,
        query="FastAPI",
        tenant_id="tenant_a",
        top_k=5,
        candidate_multiplier=4,
    )

    assert vector_service.received_arguments["top_k"] == 20
    assert bm25_service.received_arguments["top_k"] == 20


def test_hybrid_search_rejects_empty_query(
    hybrid_dependencies,
):
    service, _, _ = hybrid_dependencies

    with pytest.raises(ValueError, match="query cannot be empty"):
        service.search(
            db=None,
            query=" ",
            tenant_id="tenant_a",
        )


def test_hybrid_search_rejects_empty_tenant(
    hybrid_dependencies,
):
    service, _, _ = hybrid_dependencies

    with pytest.raises(ValueError, match="tenant_id cannot be empty"):
        service.search(
            db=None,
            query="FastAPI",
            tenant_id=" ",
        )


def test_hybrid_search_rejects_invalid_top_k(
    hybrid_dependencies,
):
    service, _, _ = hybrid_dependencies

    with pytest.raises(ValueError, match="top_k"):
        service.search(
            db=None,
            query="FastAPI",
            tenant_id="tenant_a",
            top_k=0,
        )
