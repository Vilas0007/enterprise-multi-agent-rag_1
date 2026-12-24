class ReciprocalRankFusionService:
    """
    Combine vector and keyword search rankings using RRF.

    RRF uses rank positions instead of comparing raw scores.
    """

    def fuse(
        self,
        hybrid_response: dict,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ) -> dict:
        # Validate input
        if not isinstance(hybrid_response, dict):
            raise ValueError("hybrid_response must be a dictionary.")

        tenant_id = hybrid_response.get("tenant_id")

        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        if vector_weight < 0 or keyword_weight < 0:
            raise ValueError("Weights cannot be negative.")

        if vector_weight == 0 and keyword_weight == 0:
            raise ValueError("At least one weight must be greater than zero.")

        vector_results = hybrid_response.get("vector_results", [])
        keyword_results = hybrid_response.get("keyword_results", [])

        candidates = {}

        # Process vector search rankings
        for rank, result in enumerate(vector_results, start=1):
            payload = result["payload"]

            if payload["tenant_id"] != tenant_id:
                raise ValueError("Cross-tenant result detected.")

            chunk_id = payload["chunk_id"]

            candidates[chunk_id] = {
                "id": result["id"],
                "payload": payload,
                "vector_score": result["score"],
                "keyword_score": None,
                "vector_rank": rank,
                "keyword_rank": None,
                "retrieval_sources": ["vector"],
                "rrf_score": vector_weight / (rrf_k + rank),
            }

        # Process BM25 keyword search rankings
        for rank, result in enumerate(keyword_results, start=1):
            payload = result["payload"]

            if payload["tenant_id"] != tenant_id:
                raise ValueError("Cross-tenant result detected.")

            chunk_id = payload["chunk_id"]

            keyword_rrf_score = keyword_weight / (rrf_k + rank)

            if chunk_id in candidates:
                candidate = candidates[chunk_id]

                candidate["keyword_score"] = result["score"]
                candidate["keyword_rank"] = rank
                candidate["retrieval_sources"].append("keyword")
                candidate["rrf_score"] += keyword_rrf_score

            else:
                candidates[chunk_id] = {
                    "id": result["id"],
                    "payload": payload,
                    "vector_score": None,
                    "keyword_score": result["score"],
                    "vector_rank": None,
                    "keyword_rank": rank,
                    "retrieval_sources": ["keyword"],
                    "rrf_score": keyword_rrf_score,
                }

        # Sort by combined RRF score
        fused_results = sorted(
            candidates.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        # Return only the requested number of results
        final_results = fused_results[:top_k]

        return {
            "tenant_id": tenant_id,
            "query": hybrid_response.get("query"),  # Add this field
            "top_k": top_k,
            "rrf_k": rrf_k,
            "candidate_count": len(fused_results),
            "result_count": len(final_results),
            "results": final_results,
        }
