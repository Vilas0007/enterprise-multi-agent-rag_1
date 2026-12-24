from math import isfinite

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from backend.core.config import settings


class EmbeddingService:
    """Generate and validate embeddings for documents and queries."""

    def __init__(
        self,
        embeddings_client: Embeddings | None = None,
    ) -> None:
        # Dependency injection lets tests provide a fake embedding client.
        if embeddings_client is not None:
            self.client = embeddings_client
        else:
            if not settings.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is not configured. Add it to your local .env file."
                )

            self.client = OpenAIEmbeddings(
                model=settings.embedding_model,
                api_key=settings.openai_api_key,
                dimensions=settings.embedding_dimensions,
            )

        self.expected_dimensions = settings.embedding_dimensions

    def _validate_vector(self, vector: list[float]) -> list[float]:
        """Check that a vector has the expected size and valid numbers."""

        if len(vector) != self.expected_dimensions:
            raise ValueError(
                f"Expected {self.expected_dimensions} dimensions, "
                f"but received {len(vector)}."
            )

        converted_vector = [float(value) for value in vector]

        if not all(isfinite(value) for value in converted_vector):
            raise ValueError("Embedding contains an invalid numeric value.")

        return converted_vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate one embedding for each document chunk."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document chunks cannot be empty.")

        vectors = self.client.embed_documents(texts)

        if len(vectors) != len(texts):
            raise ValueError(
                "The embedding provider returned an unexpected number of vectors."
            )

        return [self._validate_vector(vector) for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a user's search query."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        vector = self.client.embed_query(query)

        return self._validate_vector(vector)
