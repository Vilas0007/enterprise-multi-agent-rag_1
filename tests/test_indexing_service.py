import pytest

from backend.core.config import settings
from backend.models.document import Document, DocumentChunk
from backend.services.indexing_service import IndexingService


class FakeEmbeddingService:
    """Generate predictable vectors without calling OpenAI."""

    def __init__(self):
        self.received_texts = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.received_texts = texts

        return [[0.1] * settings.embedding_dimensions for _ in texts]


class FakeVectorStore:
    """Capture indexing data without connecting to Qdrant."""

    def __init__(self):
        self.received_data = None

    def upsert_chunks(self, **kwargs):
        self.received_data = kwargs


@pytest.fixture
def indexing_dependencies():
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()

    service = IndexingService(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return service, embedding_service, vector_store


@pytest.fixture
def sample_document(db_session):
    """Create a document and two chunks in the test database."""

    document = Document(
        filename="company_policy.txt",
        stored_name="tenant_a_company_policy.txt",
        tenant_id="tenant_a",
        uploaded_by_user_id=1,
        size_bytes=100,
        content_type="text/plain",
        ingestion_status="completed",
    )

    db_session.add(document)
    db_session.flush()

    chunks = [
        DocumentChunk(
            document_id=document.id,
            tenant_id="tenant_a",
            chunk_index=0,
            content="Company leave policy.",
        ),
        DocumentChunk(
            document_id=document.id,
            tenant_id="tenant_a",
            chunk_index=1,
            content="Employees receive annual leave.",
        ),
    ]

    db_session.add_all(chunks)
    db_session.commit()
    db_session.refresh(document)

    return document


def test_index_document_success(
    db_session,
    sample_document,
    indexing_dependencies,
):
    service, embedding_service, vector_store = indexing_dependencies

    result = service.index_document(
        db_session,
        document_id=sample_document.id,
        tenant_id="tenant_a",
    )

    assert result["document_id"] == sample_document.id
    assert result["tenant_id"] == "tenant_a"
    assert result["indexed_chunks"] == 2
    assert result["status"] == "indexed"

    assert len(embedding_service.received_texts) == 2

    assert vector_store.received_data["document_id"] == sample_document.id
    assert vector_store.received_data["tenant_id"] == "tenant_a"
    assert len(vector_store.received_data["vectors"]) == 2

    assert sample_document.ingestion_status == "indexed"


def test_index_document_rejects_another_tenant(
    db_session,
    sample_document,
    indexing_dependencies,
):
    service, _, _ = indexing_dependencies

    with pytest.raises(ValueError, match="Document not found"):
        service.index_document(
            db_session,
            document_id=sample_document.id,
            tenant_id="tenant_b",
        )


def test_index_document_rejects_document_without_chunks(
    db_session,
    indexing_dependencies,
):
    document = Document(
        filename="empty.txt",
        stored_name="tenant_a_empty.txt",
        tenant_id="tenant_a",
        uploaded_by_user_id=1,
        size_bytes=10,
        content_type="text/plain",
        ingestion_status="completed",
    )

    db_session.add(document)
    db_session.commit()
    db_session.refresh(document)

    service, _, _ = indexing_dependencies

    with pytest.raises(ValueError, match="no chunks"):
        service.index_document(
            db_session,
            document_id=document.id,
            tenant_id="tenant_a",
        )


def test_index_document_does_not_mark_indexed_when_embedding_fails(
    db_session,
    sample_document,
):
    class FailingEmbeddingService:
        def embed_documents(self, texts):
            raise RuntimeError("Embedding provider failed")

    vector_store = FakeVectorStore()

    service = IndexingService(
        embedding_service=FailingEmbeddingService(),
        vector_store=vector_store,
    )

    with pytest.raises(RuntimeError, match="Embedding provider failed"):
        service.index_document(
            db_session,
            document_id=sample_document.id,
            tenant_id="tenant_a",
        )

    assert sample_document.ingestion_status == "completed"
    assert vector_store.received_data is None


def test_index_document_propagates_vector_store_failure(
    db_session,
    sample_document,
):
    class FailingVectorStore:
        def upsert_chunks(self, **kwargs):
            raise RuntimeError("Qdrant indexing failed")

    service = IndexingService(
        embedding_service=FakeEmbeddingService(),
        vector_store=FailingVectorStore(),
    )

    with pytest.raises(RuntimeError, match="Qdrant indexing failed"):
        service.index_document(
            db_session,
            document_id=sample_document.id,
            tenant_id="tenant_a",
        )

    assert sample_document.ingestion_status == "completed"
