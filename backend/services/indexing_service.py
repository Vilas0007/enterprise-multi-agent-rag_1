from sqlalchemy.orm import Session

from backend.models.document import Document
from backend.repositories.document_repository import (
    get_document_by_id,
    get_document_chunks,
)
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import VectorStore


class IndexingService:
    """Generate embeddings and index document chunks in Qdrant."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        # Dependency injection makes the service easy to test.
        self.embedding_service = (
            embedding_service if embedding_service is not None else EmbeddingService()
        )

        self.vector_store = vector_store if vector_store is not None else VectorStore()

    def index_document(
        self,
        db: Session,
        *,
        document_id: int,
        tenant_id: str,
    ) -> dict:
        """Index all chunks belonging to a document and tenant."""

        # Step 1: Retrieve the document with tenant isolation.
        document: Document | None = get_document_by_id(
            db,
            document_id=document_id,
            tenant_id=tenant_id,
        )

        if document is None:
            raise ValueError("Document not found for the specified tenant.")

        # Step 2: Retrieve the document's chunks from SQL.
        chunks = get_document_chunks(
            db,
            document_id=document_id,
            tenant_id=tenant_id,
        )

        if not chunks:
            raise ValueError("Cannot index this document because it has no chunks.")

        # Step 3: Prepare chunk information.
        chunk_ids = [chunk.id for chunk in chunks]

        chunk_indices = [chunk.chunk_index for chunk in chunks]

        texts = [chunk.content for chunk in chunks]

        # Step 4: Generate embeddings.
        vectors = self.embedding_service.embed_documents(texts)

        if len(vectors) != len(chunks):
            raise ValueError(
                "The number of generated embeddings "
                "does not match the number of chunks."
            )

        # Step 5: Store vectors and metadata in Qdrant.
        self.vector_store.upsert_chunks(
            document_id=document_id,
            tenant_id=tenant_id,
            chunk_ids=chunk_ids,
            chunk_indices=chunk_indices,
            texts=texts,
            vectors=vectors,
        )

        # Step 6: Update SQL status after successful vector indexing.
        document.ingestion_status = "indexed"

        db.commit()
        db.refresh(document)

        # Step 7: Return the indexing result.
        return {
            "document_id": document.id,
            "tenant_id": document.tenant_id,
            "filename": document.filename,
            "indexed_chunks": len(chunks),
            "status": document.ingestion_status,
        }
