"""LangGraph node for evaluating retrieved document context."""

import logging
from typing import Any, Callable

from backend.agents.state import AgentState
from backend.services.retrieval_evaluation_service import (
    RetrievalEvaluationService,
)

logger = logging.getLogger(__name__)


def create_retrieval_evaluator_node(
    *,
    evaluation_service: RetrievalEvaluationService,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a LangGraph-compatible retrieval evaluator node."""

    def retrieval_evaluator_node(
        state: AgentState,
    ) -> dict[str, Any]:
        """Evaluate the retrieved chunks in the current graph state."""

        question = state.get("question", "").strip()
        tenant_id = state.get("tenant_id", "").strip()
        results = state.get("retrieval_results", [])

        if not question:
            return {
                "retrieval_evaluation": {},
                "error": "The evaluation question cannot be empty.",
            }

        if not tenant_id:
            return {
                "retrieval_evaluation": {},
                "error": "Tenant ID is required for evaluation.",
            }

        if not isinstance(results, list):
            return {
                "retrieval_evaluation": {},
                "error": "Retrieved results must be a list.",
            }

        try:
            evaluation = evaluation_service.evaluate(
                question,
                results,
                tenant_id=tenant_id,
            )

            if evaluation.get("tenant_id") != tenant_id:
                logger.error("Evaluation returned an unexpected tenant ID.")

                return {
                    "retrieval_evaluation": {},
                    "error": "Evaluation returned an invalid tenant.",
                }

            return {
                "retrieval_evaluation": evaluation,
                "error": None,
            }

        except Exception:
            logger.exception("Retrieval evaluator node failed.")

            return {
                "retrieval_evaluation": {},
                "error": "Retrieval evaluation execution failed.",
            }

    return retrieval_evaluator_node
