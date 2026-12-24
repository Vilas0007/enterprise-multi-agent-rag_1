from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import VectorStore


class RetrievalService:
    """Retrieve relevant document chunks using vector similarity."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        # Dependency injection allows tests to use fake services.
        self.embedding_service = (
            embedding_service if embedding_service is not None else EmbeddingService()
        )

        self.vector_store = vector_store if vector_store is not None else VectorStore()

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 5,
    ) -> dict:
        """Find the most relevant chunks for a user's question."""

        # Step 1: Validate the search inputs.
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Step 2: Convert the user's question into an embedding.
        query_vector = self.embedding_service.embed_query(query)

        # Step 3: Search Qdrant using the tenant filter.
        matches = self.vector_store.search(
            query_vector=query_vector,
            tenant_id=tenant_id,
            limit=top_k,
        )

        # Step 4: Return the matching chunks and similarity scores.
        return {
            "query": query.strip(),
            "tenant_id": tenant_id,
            "result_count": len(matches),
            "results": matches,
        }
