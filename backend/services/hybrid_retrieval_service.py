from sqlalchemy.orm import Session

from backend.services.bm25_service import BM25Service
from backend.services.retrieval_service import RetrievalService


class HybridRetrievalService:
    """Retrieve document chunks using both vector and keyword search."""

    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        bm25_service: BM25Service | None = None,
    ) -> None:
        self.retrieval_service = (
            retrieval_service if retrieval_service is not None else RetrievalService()
        )

        self.bm25_service = bm25_service if bm25_service is not None else BM25Service()

    def search(
        self,
        db: Session,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 5,
        candidate_multiplier: int = 3,
    ) -> dict:
        """Collect and merge vector and keyword retrieval candidates."""

        # Step 1: Validate inputs.
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be greater than zero.")

        # Retrieve more candidates than the final requested count.
        candidate_k = top_k * candidate_multiplier

        # Step 2: Perform vector similarity search.
        vector_response = self.retrieval_service.search(
            query,
            tenant_id=tenant_id,
            top_k=candidate_k,
        )

        vector_results = vector_response["results"]

        # Step 3: Perform BM25 keyword search.
        keyword_results = self.bm25_service.search(
            db,
            query,
            tenant_id=tenant_id,
            top_k=candidate_k,
        )

        # Step 4: Merge results using chunk IDs.
        candidates = {}

        for result in vector_results:
            payload = result["payload"]
            chunk_id = payload["chunk_id"]

            candidates[chunk_id] = {
                "id": result["id"],
                "payload": payload,
                "vector_score": result["score"],
                "keyword_score": None,
                "retrieval_sources": ["vector"],
            }

        for result in keyword_results:
            payload = result["payload"]
            chunk_id = payload["chunk_id"]

            if chunk_id in candidates:
                # The same chunk was found by both methods.
                candidates[chunk_id]["keyword_score"] = result["score"]

                candidates[chunk_id]["retrieval_sources"].append("keyword")
            else:
                # This chunk was found only by BM25.
                candidates[chunk_id] = {
                    "id": result["id"],
                    "payload": payload,
                    "vector_score": None,
                    "keyword_score": result["score"],
                    "retrieval_sources": ["keyword"],
                }

        # Step 5: Return both rankings and the merged candidates.
        merged_candidates = list(candidates.values())

        return {
            "query": query.strip(),
            "tenant_id": tenant_id,
            "top_k": top_k,
            "candidate_count": len(merged_candidates),
            "vector_result_count": len(vector_results),
            "keyword_result_count": len(keyword_results),
            "vector_results": vector_results,
            "keyword_results": keyword_results,
            "candidates": merged_candidates,
        }
