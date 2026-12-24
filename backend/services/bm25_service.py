import re

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from backend.models.document import DocumentChunk
from backend.repositories.document_repository import (
    get_tenant_document_chunks,
)


class BM25Service:
    """
    Perform keyword-based document retrieval using BM25.

    The SQL database provides tenant-specific chunks.
    BM25 ranks those chunks according to query keywords.
    """

    def _tokenize(self, text: str) -> list[str]:
        """
        Convert text into lowercase word tokens.

        Example:
            "FastAPI is a Python framework!"
            becomes:
            ["fastapi", "is", "a", "python", "framework"]
        """

        return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())

    def search(
        self,
        db: Session,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 5,
    ) -> list[dict]:
        """Return the most relevant keyword-matched chunks."""

        # Step 1: Validate inputs.
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Step 2: Tokenize the user's query.
        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        # Step 3: Load only this tenant's document chunks.
        chunks: list[DocumentChunk] = get_tenant_document_chunks(
            db,
            tenant_id=tenant_id,
        )

        if not chunks:
            return []

        # Step 4: Tokenize every document chunk.
        tokenized_corpus = [self._tokenize(chunk.content) for chunk in chunks]

        # Exclude empty chunks from the BM25 corpus.
        valid_items = [
            (chunk, tokens) for chunk, tokens in zip(chunks, tokenized_corpus) if tokens
        ]

        if not valid_items:
            return []

        valid_chunks = [item[0] for item in valid_items]
        valid_corpus = [item[1] for item in valid_items]

        # Step 5: Build the BM25 ranking model.
        bm25 = BM25Okapi(valid_corpus)

        # Step 6: Calculate relevance scores.
        scores = bm25.get_scores(query_tokens)

        # Step 7: Sort chunks by their BM25 scores.
        ranked_results = sorted(
            zip(valid_chunks, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        results = []

        for chunk, score in ranked_results:
            score = float(score)

            # Ignore chunks with no keyword relevance.
            if score <= 0:
                continue

            results.append(
                {
                    "id": f"chunk-{chunk.id}",
                    "score": score,
                    "payload": {
                        "document_id": chunk.document_id,
                        "chunk_id": chunk.id,
                        "chunk_index": chunk.chunk_index,
                        "tenant_id": chunk.tenant_id,
                        "text": chunk.content,
                    },
                }
            )

            if len(results) >= top_k:
                break

        return results
