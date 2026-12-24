
import logging
from typing import Any, Callable

from backend.agents.state import AgentState
from backend.services.query_rewrite_service import QueryRewriteService

logger = logging.getLogger(__name__)


def create_corrective_query_node(
    *,
    query_rewrite_service: QueryRewriteService,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a LangGraph node for corrective query generation."""

    def corrective_query_execution_node(
        state: AgentState,
    ) -> dict[str, Any]:
        """Generate a better query using evaluator feedback."""

        # Preserve a valid retry count on every return path.
        existing_retry_count = state.get("retry_count", 0)

        if (
            not isinstance(existing_retry_count, int)
            or isinstance(existing_retry_count, bool)
            or existing_retry_count < 0
        ):
            safe_retry_count = 0
        else:
            safe_retry_count = existing_retry_count

        current_query = state.get("current_query") or state.get("question")

        def stop(
            reason: str,
            status: str = "stopped",
        ) -> dict[str, Any]:
            """Stop correction without losing retry state."""
            return {
                "needs_correction": False,
                "correction_status": status,
                "correction_reason": reason,
                "retry_count": safe_retry_count,
                "corrected_query": current_query,
            }

        # 1. Check whether reflection requested correction.
        if state.get("needs_correction") is not True:
            return stop("Corrective query generation was not requested.")

        # 2. Validate original question, current query and tenant.
        question = state.get("question")
        tenant_id = state.get("tenant_id")

        if not isinstance(question, str) or not question.strip():
            return stop("Original question is missing.")

        if (
            not isinstance(current_query, str)
            or not current_query.strip()
        ):
            return stop("Current search query is invalid.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            return stop("Tenant ID is missing.")

        # 3. Validate evaluator feedback.
        evaluation = state.get("retrieval_evaluation")

        if not isinstance(evaluation, dict):
            return stop("Retrieval evaluation is unavailable.")

        if evaluation.get("evaluation_status") != "success":
            return stop("Retrieval evaluation was not successful.")

        if evaluation.get("is_sufficient") is not False:
            return stop("Corrective retrieval is not required.")

        correction_reason = evaluation.get("reasoning")

        if (
            not isinstance(correction_reason, str)
            or not correction_reason.strip()
        ):
            return stop("Evaluator feedback is missing.")

        # 4. Validate retry configuration.
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 1)

        if (
            not isinstance(retry_count, int)
            or isinstance(retry_count, bool)
            or retry_count < 0
        ):
            return stop("Invalid retry count.")

        if (
            not isinstance(max_retries, int)
            or isinstance(max_retries, bool)
            or max_retries < 0
        ):
            return stop("Invalid maximum retry configuration.")

        if retry_count >= max_retries:
            return stop("Maximum corrective retrieval attempts reached.")

        # 5. Generate a corrective query.
        try:
            result = query_rewrite_service.correct_query(
                current_query,
                correction_reason,
                tenant_id=tenant_id,
            )

            if not isinstance(result, dict):
                raise ValueError("Invalid corrective query response.")

            if result.get("tenant_id") != tenant_id:
                raise ValueError(
                    "Corrective query returned an invalid tenant."
                )

            corrected_query = result.get("corrected_query")

            if (
                result.get("correction_status") != "success"
                or not isinstance(corrected_query, str)
                or not corrected_query.strip()
            ):
                return stop(
                    "Corrective query generation failed. "
                    "Retrieval stopped safely.",
                    status="fallback",
                )

            corrected_query = corrected_query.strip()

            # 6. Avoid repeating the same search query.
            if corrected_query.casefold() == current_query.casefold():
                return stop(
                    "Corrective query did not improve the search "
                    "query. Retrieval stopped safely.",
                    status="fallback",
                )

            # 7. Update state for the next retrieval attempt.
            return {
                "original_question": question,
                "current_query": corrected_query,
                "corrected_query": corrected_query,
                "retry_count": retry_count + 1,
                "needs_correction": False,
                "correction_status": "success",
                "correction_reason": (
                    "A corrected search query was generated successfully."
                ),
                "error": None,
            }

        except Exception:
            logger.exception("Corrective query generation failed.")

            return stop(
                "Corrective query generation failed. "
                "Retrieval stopped safely.",
                status="fallback",
            )

    return corrective_query_execution_node
