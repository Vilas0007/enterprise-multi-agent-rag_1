from typing import Any

from sqlalchemy.orm import Session

from backend.services.cross_encoder_service import CrossEncoderService
from backend.services.hybrid_retrieval_service import HybridRetrievalService
from backend.services.mmr_service import MMRService
from backend.services.query_rewrite_service import QueryRewriteService
from backend.services.reranking_fusion_service import (
    ReciprocalRankFusionService,
)


class AdvancedRetrievalPipeline:
    """Orchestrate the complete advanced retrieval workflow."""

    def __init__(
        self,
        query_rewrite_service: QueryRewriteService | None = None,
        hybrid_retrieval_service: HybridRetrievalService | None = None,
        rrf_service: ReciprocalRankFusionService | None = None,
        mmr_service: MMRService | None = None,
        cross_encoder_service: CrossEncoderService | None = None,
    ) -> None:
        # Dependency injection makes each stage independently testable.
        self.query_rewrite_service = (
            query_rewrite_service
            if query_rewrite_service is not None
            else QueryRewriteService()
        )

        self.hybrid_retrieval_service = (
            hybrid_retrieval_service
            if hybrid_retrieval_service is not None
            else HybridRetrievalService()
        )

        self.rrf_service = (
            rrf_service if rrf_service is not None else ReciprocalRankFusionService()
        )

        self.mmr_service = mmr_service if mmr_service is not None else MMRService()

        self.cross_encoder_service = (
            cross_encoder_service
            if cross_encoder_service is not None
            else CrossEncoderService()
        )

    def search(
        self,
        db: Session,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 5,
        candidate_multiplier: int = 3,
        rrf_k: int = 60,
        lambda_mult: float = 0.7,
    ) -> dict[str, Any]:
        """Run query rewriting, hybrid retrieval and reranking."""

        # Step 1: Validate pipeline inputs.
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if (
            not isinstance(candidate_multiplier, int)
            or isinstance(candidate_multiplier, bool)
            or candidate_multiplier <= 0
        ):
            raise ValueError("candidate_multiplier must be a positive integer.")

        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")

        if (
            not isinstance(lambda_mult, (int, float))
            or isinstance(lambda_mult, bool)
            or not 0 <= lambda_mult <= 1
        ):
            raise ValueError("lambda_mult must be between 0 and 1.")

        original_query = query.strip()

        # Retrieve a larger pool than the final number of results.
        candidate_k = top_k * candidate_multiplier

        # MMR selects a smaller, diverse subset before reranking.
        # For example: top_k=5 -> MMR selects at most 10 candidates.
        mmr_candidate_k = min(candidate_k, top_k * 2)

        # Step 2: Rewrite the query.
        rewrite_response = self.query_rewrite_service.rewrite(
            original_query,
            tenant_id=tenant_id,
        )

        rewritten_query = rewrite_response["rewritten_query"]

        if not isinstance(rewritten_query, str) or not rewritten_query.strip():
            raise ValueError("Query rewriting returned an invalid query.")

        # Step 3: Perform vector and BM25 hybrid retrieval.
        hybrid_response = self.hybrid_retrieval_service.search(
            db,
            rewritten_query,
            tenant_id=tenant_id,
            top_k=top_k,
            candidate_multiplier=candidate_multiplier,
        )

        if hybrid_response.get("tenant_id") != tenant_id:
            raise ValueError("Hybrid retrieval returned an invalid tenant.")

        # Step 4: Combine vector and keyword rankings using RRF.
        fused_response = self.rrf_service.fuse(
            hybrid_response,
            top_k=candidate_k,
            rrf_k=rrf_k,
        )

        if fused_response.get("tenant_id") != tenant_id:
            raise ValueError("RRF returned an invalid tenant.")

        # Step 5: Select relevant and diverse candidates using MMR.
        mmr_response = self.mmr_service.search(
            fused_response,
            top_k=mmr_candidate_k,
            lambda_mult=lambda_mult,
        )

        if mmr_response.get("tenant_id") != tenant_id:
            raise ValueError("MMR returned an invalid tenant.")

        # MMR's empty-results response may not include the query.
        # Add it so Cross-Encoder receives a consistent input.
        cross_encoder_input = {
            **mmr_response,
            "query": rewritten_query,
        }

        # Step 6: Rerank the diverse candidates using Cross-Encoder.
        reranked_response = self.cross_encoder_service.rerank(
            cross_encoder_input,
            top_k=top_k,
        )

        if reranked_response.get("tenant_id") != tenant_id:
            raise ValueError("Cross-Encoder returned an invalid tenant.")

        # Step 7: Return the final pipeline response.
        return {
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "was_rewritten": rewrite_response["was_rewritten"],
            "rewrite_status": rewrite_response["rewrite_status"],
            "tenant_id": tenant_id,
            "top_k": top_k,
            "candidate_limit": candidate_k,
            "hybrid_candidate_count": hybrid_response["candidate_count"],
            "rrf_candidate_count": fused_response["candidate_count"],
            "mmr_candidate_limit": mmr_candidate_k,
            "mmr_result_count": mmr_response["result_count"],
            "final_result_count": reranked_response["result_count"],
            "results": reranked_response["results"],
        }
