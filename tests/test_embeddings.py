import pytest

from langchain_core.embeddings import Embeddings

from backend.services.embedding_service import EmbeddingService


class FakeEmbeddings(Embeddings):
    """Fake embedding provider. It never calls the OpenAI API."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 1536 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.2] * 1536


def create_service() -> EmbeddingService:
    """Create the service with a fake provider."""

    return EmbeddingService(embeddings_client=FakeEmbeddings())


def test_embed_documents_returns_one_vector_per_chunk():
    service = create_service()

    vectors = service.embed_documents(
        [
            "FastAPI is a Python web framework.",
            "Qdrant is a vector database.",
        ]
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 1536
    assert len(vectors[1]) == 1536


def test_embed_query_returns_vector():
    service = create_service()

    vector = service.embed_query("What is FastAPI?")

    assert len(vector) == 1536
    assert vector[0] == 0.2


def test_embed_documents_handles_empty_list():
    service = create_service()

    vectors = service.embed_documents([])

    assert vectors == []


def test_embed_documents_rejects_empty_chunk():
    service = create_service()

    with pytest.raises(ValueError, match="cannot be empty"):
        service.embed_documents(["Valid text", "   "])


def test_embed_query_rejects_empty_query():
    service = create_service()

    with pytest.raises(ValueError, match="cannot be empty"):
        service.embed_query("")


def test_embed_documents_rejects_wrong_dimensions():
    class WrongDimensionEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 10 for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [0.1] * 10

    service = EmbeddingService(embeddings_client=WrongDimensionEmbeddings())

    with pytest.raises(ValueError, match="Expected 1536 dimensions"):
        service.embed_documents(["Test document"])
