
"""LangGraph node for executing the advanced retrieval pipeline."""

import logging
from typing import Any, Callable

from sqlalchemy.orm import Session

from backend.agents.state import AgentState
from backend.services.advanced_retrieval_pipeline import (
    AdvancedRetrievalPipeline,
)

logger = logging.getLogger(__name__)


def create_retrieval_node(
    *,
    db: Session,
    pipeline: AdvancedRetrievalPipeline,
    top_k: int = 5,
) -> Callable[[AgentState], dict[str, Any]]:
    """
    Create a retrieval node with injected database and pipeline dependencies.

    Uses current_query after corrective query generation.
    Otherwise, it uses the original user question.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    def retrieval_execution_node(
        state: AgentState,
    ) -> dict[str, Any]:
        """Execute advanced retrieval for the current search query."""

        question = state.get("question", "")
        search_query = state.get("current_query") or question
        tenant_id = state.get("tenant_id", "")

        if not isinstance(search_query, str) or not search_query.strip():
            return {
                "retrieval_results": [],
                "retrieval_metadata": {},
                "error": "The retrieval question cannot be empty.",
            }

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            return {
                "retrieval_results": [],
                "retrieval_metadata": {},
                "error": "Tenant ID is required for retrieval.",
            }

        try:
            response = pipeline.search(
                db,
                search_query.strip(),
                tenant_id=tenant_id.strip(),
                top_k=top_k,
            )

            # Never accept results associated with another tenant.
            if response.get("tenant_id") != tenant_id.strip():
                logger.error("Retrieval returned an unexpected tenant ID.")

                return {
                    "retrieval_results": [],
                    "retrieval_metadata": {},
                    "error": "Retrieval returned an invalid tenant.",
                }

            results = response.get("results", [])

            if not isinstance(results, list):
                raise ValueError("Retrieval pipeline returned invalid results.")

            # Keep pipeline statistics separate from retrieved chunks.
            metadata = {
                "requested_query": search_query.strip(),
                "original_question": question,
                "original_query": response.get("original_query"),
                "rewritten_query": response.get("rewritten_query"),
                "was_rewritten": response.get("was_rewritten"),
                "rewrite_status": response.get("rewrite_status"),
                "top_k": response.get("top_k"),
                "candidate_limit": response.get("candidate_limit"),
                "hybrid_candidate_count": response.get(
                    "hybrid_candidate_count"
                ),
                "rrf_candidate_count": response.get("rrf_candidate_count"),
                "mmr_result_count": response.get("mmr_result_count"),
                "final_result_count": response.get("final_result_count"),
            }

            return {
                "retrieval_results": results,
                "retrieval_metadata": metadata,
                "error": None,
            }

        except Exception:
            logger.exception("Advanced retrieval failed for the current request.")

            return {
                "retrieval_results": [],
                "retrieval_metadata": {},
                "error": "Advanced retrieval execution failed.",
            }

    return retrieval_execution_node
