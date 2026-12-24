from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.core.config import settings


class VectorStore:
    """Store and search document embeddings using Qdrant."""

    def __init__(
        self,
        client: QdrantClient | None = None,
    ) -> None:
        # Use an injected client during tests.
        # Otherwise, create a persistent local Qdrant database.
        if client is not None:
            self.client = client
        else:
            self.client = QdrantClient(path=str(settings.qdrant_storage_path))

        self.collection_name = settings.qdrant_collection_name
        self.vector_size = settings.embedding_dimensions

        self._create_collection_if_missing()

    def _create_collection_if_missing(self) -> None:
        """Create the vector collection if it does not exist."""

        if self.client.collection_exists(self.collection_name):
            collection_info = self.client.get_collection(self.collection_name)

            configured_size = collection_info.config.params.vectors.size

            if configured_size != self.vector_size:
                raise ValueError(
                    f"Qdrant collection has {configured_size} dimensions, "
                    f"but configuration expects {self.vector_size}. "
                    "Use a new collection name or migrate the collection."
                )

            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE,
            ),
        )

    def _validate_vector(self, vector: list[float]) -> None:
        """Validate the vector dimension."""

        if len(vector) != self.vector_size:
            raise ValueError(
                f"Expected {self.vector_size} dimensions, but received {len(vector)}."
            )

    def upsert_chunks(
        self,
        *,
        document_id: int,
        tenant_id: str,
        chunk_ids: list[int],
        chunk_indices: list[int],
        texts: list[str],
        vectors: list[list[float]],
    ) -> None:
        """
        Insert or update document chunk vectors.

        Deterministic point IDs make repeated indexing idempotent.
        """

        if document_id <= 0:
            raise ValueError("document_id must be greater than zero.")

        if not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if not (len(chunk_ids) == len(chunk_indices) == len(texts) == len(vectors)):
            raise ValueError(
                "Chunk IDs, indices, texts, and vectors "
                "must have the same number of items."
            )

        if not texts:
            return

        points = []

        for chunk_id, chunk_index, text, vector in zip(
            chunk_ids,
            chunk_indices,
            texts,
            vectors,
        ):
            if chunk_id <= 0:
                raise ValueError("chunk_id must be greater than zero.")

            if chunk_index < 0:
                raise ValueError("chunk_index cannot be negative.")

            if not text.strip():
                raise ValueError("Chunk text cannot be empty.")

            self._validate_vector(vector)

            # The same tenant/document/chunk combination
            # always generates the same point ID.
            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{tenant_id}:{document_id}:{chunk_id}",
                )
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": document_id,
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_index,
                        "tenant_id": tenant_id,
                        "text": text,
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        *,
        query_vector: list[float],
        tenant_id: str,
        limit: int = 5,
    ) -> list[dict]:
        """Search vectors belonging only to the specified tenant."""

        if not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        self._validate_vector(query_vector)

        # Qdrant applies this filter inside vector retrieval.
        tenant_filter = Filter(
            must=[
                FieldCondition(
                    key="tenant_id",
                    match=MatchValue(value=tenant_id),
                )
            ]
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=tenant_filter,
            limit=limit,
            with_payload=True,
        )

        results = []

        for point in response.points:
            results.append(
                {
                    "id": str(point.id),
                    "score": point.score,
                    "payload": point.payload or {},
                }
            )

        return results

    def delete_document(
        self,
        *,
        document_id: int,
        tenant_id: str,
    ) -> None:
        """Delete a document's vectors within the specified tenant."""

        if document_id <= 0:
            raise ValueError("document_id must be greater than zero.")

        if not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        document_filter = Filter(
            must=[
                FieldCondition(
                    key="tenant_id",
                    match=MatchValue(value=tenant_id),
                ),
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                ),
            ]
        )

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=document_filter,
            wait=True,
        )

    def close(self) -> None:
        """Close the Qdrant client."""

        self.client.close()
