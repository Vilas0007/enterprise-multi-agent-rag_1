import pytest
from qdrant_client import QdrantClient

from backend.services.vector_store import VectorStore


@pytest.fixture
def vector_store():
    """Create an isolated in-memory Qdrant instance for each test."""

    client = QdrantClient(":memory:")
    store = VectorStore(client=client)

    yield store

    store.close()


def make_vector(value: float = 0.1) -> list[float]:
    """Create a test vector with the configured dimensions."""

    from backend.core.config import settings

    return [value] * settings.embedding_dimensions


def test_upsert_and_search_chunks(vector_store):
    vector_store.upsert_chunks(
        document_id=1,
        tenant_id="tenant_a",
        chunk_ids=[101, 102],
        chunk_indices=[0, 1],
        texts=[
            "FastAPI is a Python framework.",
            "Qdrant is a vector database.",
        ],
        vectors=[
            make_vector(0.1),
            make_vector(0.2),
        ],
    )

    results = vector_store.search(
        query_vector=make_vector(0.1),
        tenant_id="tenant_a",
        limit=5,
    )

    assert len(results) == 2
    assert results[0]["payload"]["tenant_id"] == "tenant_a"
    assert results[0]["payload"]["document_id"] == 1


def test_search_does_not_return_another_tenants_vectors(vector_store):
    vector_store.upsert_chunks(
        document_id=1,
        tenant_id="tenant_a",
        chunk_ids=[101],
        chunk_indices=[0],
        texts=["Tenant A private document."],
        vectors=[make_vector()],
    )

    vector_store.upsert_chunks(
        document_id=2,
        tenant_id="tenant_b",
        chunk_ids=[201],
        chunk_indices=[0],
        texts=["Tenant B private document."],
        vectors=[make_vector()],
    )

    results = vector_store.search(
        query_vector=make_vector(),
        tenant_id="tenant_a",
    )

    assert len(results) == 1
    assert results[0]["payload"]["tenant_id"] == "tenant_a"
    assert results[0]["payload"]["document_id"] == 1


def test_reindexing_same_chunk_does_not_create_duplicate(vector_store):
    arguments = {
        "document_id": 1,
        "tenant_id": "tenant_a",
        "chunk_ids": [101],
        "chunk_indices": [0],
        "texts": ["Same document chunk."],
        "vectors": [make_vector()],
    }

    vector_store.upsert_chunks(**arguments)
    vector_store.upsert_chunks(**arguments)

    results = vector_store.search(
        query_vector=make_vector(),
        tenant_id="tenant_a",
    )

    assert len(results) == 1


def test_upsert_rejects_mismatched_input_lengths(vector_store):
    with pytest.raises(ValueError, match="same number of items"):
        vector_store.upsert_chunks(
            document_id=1,
            tenant_id="tenant_a",
            chunk_ids=[101, 102],
            chunk_indices=[0],
            texts=["One chunk"],
            vectors=[make_vector()],
        )


def test_upsert_rejects_wrong_vector_dimensions(vector_store):
    with pytest.raises(ValueError, match="Expected"):
        vector_store.upsert_chunks(
            document_id=1,
            tenant_id="tenant_a",
            chunk_ids=[101],
            chunk_indices=[0],
            texts=["Test chunk"],
            vectors=[[0.1] * 10],
        )


def test_search_rejects_invalid_limit(vector_store):
    with pytest.raises(ValueError, match="limit"):
        vector_store.search(
            query_vector=make_vector(),
            tenant_id="tenant_a",
            limit=0,
        )


def test_delete_document_only_deletes_its_tenant_vectors(vector_store):
    vector_store.upsert_chunks(
        document_id=1,
        tenant_id="tenant_a",
        chunk_ids=[101],
        chunk_indices=[0],
        texts=["Tenant A document."],
        vectors=[make_vector()],
    )

    vector_store.upsert_chunks(
        document_id=1,
        tenant_id="tenant_b",
        chunk_ids=[201],
        chunk_indices=[0],
        texts=["Tenant B document."],
        vectors=[make_vector()],
    )

    vector_store.delete_document(
        document_id=1,
        tenant_id="tenant_a",
    )

    tenant_a_results = vector_store.search(
        query_vector=make_vector(),
        tenant_id="tenant_a",
    )

    tenant_b_results = vector_store.search(
        query_vector=make_vector(),
        tenant_id="tenant_b",
    )

    assert tenant_a_results == []
    assert len(tenant_b_results) == 1
