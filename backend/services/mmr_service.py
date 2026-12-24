from math import isfinite, sqrt

from backend.services.embedding_service import EmbeddingService


class MMRService:
    """
    Select relevant and diverse document chunks using
    Maximum Marginal Relevance (MMR).
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self.embedding_service = (
            embedding_service if embedding_service is not None else EmbeddingService()
        )

    @staticmethod
    def _cosine_similarity(
        vector_a: list[float],
        vector_b: list[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""

        if len(vector_a) != len(vector_b):
            raise ValueError("Embedding dimensions do not match.")

        dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

        norm_a = sqrt(sum(value * value for value in vector_a))
        norm_b = sqrt(sum(value * value for value in vector_b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def search(
        self,
        fused_response: dict,
        *,
        top_k: int = 5,
        lambda_mult: float = 0.7,
    ) -> dict:
        """
        Select final chunks using relevance and diversity.

        lambda_mult:
            1.0 = relevance only
            0.0 = diversity only
            0.7 = balanced, with more importance on relevance
        """

        # Step 1: Validate input.
        if not isinstance(fused_response, dict):
            raise ValueError("fused_response must be a dictionary.")

        tenant_id = fused_response.get("tenant_id")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not isinstance(lambda_mult, (int, float)):
            raise ValueError("lambda_mult must be a number.")

        if not isfinite(lambda_mult) or not 0 <= lambda_mult <= 1:
            raise ValueError("lambda_mult must be between 0 and 1.")

        candidates = fused_response.get("results", [])

        if not isinstance(candidates, list):
            raise ValueError("results must be a list.")

        # Step 2: Validate tenant ownership and candidate text.
        unique_candidates = {}
        for candidate in candidates:
            payload = candidate.get("payload", {})

            if payload.get("tenant_id") != tenant_id:
                raise ValueError("Cross-tenant result detected.")

            chunk_id = payload.get("chunk_id")
            text = payload.get("text")

            if chunk_id is None:
                raise ValueError("Candidate is missing chunk_id.")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Candidate text cannot be empty.")

            # Avoid selecting the same chunk more than once.
            unique_candidates[chunk_id] = candidate

        candidate_list = list(unique_candidates.values())

        if not candidate_list:
            return {
                "tenant_id": tenant_id,
                "top_k": top_k,
                "lambda_mult": lambda_mult,
                "candidate_count": 0,
                "result_count": 0,
                "results": [],
            }

        # Step 3: Generate query and candidate embeddings.
        query = fused_response.get("query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        texts = [candidate["payload"]["text"] for candidate in candidate_list]

        query_vector = self.embedding_service.embed_query(query)

        document_vectors = self.embedding_service.embed_documents(texts)

        if len(document_vectors) != len(candidate_list):
            raise ValueError(
                "Embedding provider returned an unexpected number of candidate vectors."
            )

        if not query_vector:
            raise ValueError("Query embedding cannot be empty.")

        if not all(isfinite(value) for value in query_vector):
            raise ValueError("Query embedding contains invalid values.")

        for vector in document_vectors:
            if len(vector) != len(query_vector):
                raise ValueError("Embedding dimensions do not match.")

            if not all(isfinite(value) for value in vector):
                raise ValueError("Candidate embedding contains invalid values.")

        # Step 4: Calculate query relevance for every candidate.
        remaining = []

        for candidate, vector in zip(
            candidate_list,
            document_vectors,
        ):
            relevance_score = self._cosine_similarity(
                query_vector,
                vector,
            )

            remaining.append(
                {
                    "candidate": candidate,
                    "vector": vector,
                    "relevance_score": relevance_score,
                }
            )

        # Step 5: Greedily select the most relevant and diverse chunks.
        selected = []

        selection_count = min(top_k, len(remaining))

        for _ in range(selection_count):
            best_item = None
            best_mmr_score = float("-inf")
            best_diversity_score = 0.0

            for item in remaining:
                relevance_score = item["relevance_score"]

                if selected:
                    # Find similarity to the most similar selected chunk.
                    diversity_score = max(
                        self._cosine_similarity(
                            item["vector"],
                            selected_item["vector"],
                        )
                        for selected_item in selected
                    )
                else:
                    diversity_score = 0.0

                # MMR = relevance - redundancy penalty.
                mmr_score = (
                    lambda_mult * relevance_score - (1 - lambda_mult) * diversity_score
                )

                if mmr_score > best_mmr_score:
                    best_item = item
                    best_mmr_score = mmr_score
                    best_diversity_score = diversity_score

            if best_item is None:
                break

            best_item["candidate"]["mmr_score"] = best_mmr_score
            best_item["candidate"]["relevance_score"] = best_item["relevance_score"]
            best_item["candidate"]["diversity_score"] = best_diversity_score

            selected.append(best_item)

            remaining.remove(best_item)

        # Step 6: Return final MMR-selected results.
        final_results = [item["candidate"] for item in selected]

        return {
            "tenant_id": tenant_id,
            "top_k": top_k,
            "lambda_mult": lambda_mult,
            "candidate_count": len(candidate_list),
            "result_count": len(final_results),
            "results": final_results,
        }
