
import logging
from typing import Any

from sqlalchemy.orm import Session

from backend.agents.state import AgentState
from backend.services.answer_generation_service import AnswerGenerationService


logger = logging.getLogger(__name__)


def create_answer_generation_node(
    db: Session,
    answer_generation_service: AnswerGenerationService,
):
    """Create the LangGraph answer-generation node."""

    def answer_generation_node(state: AgentState) -> dict[str, Any]:
        question = state.get("question")
        tenant_id = state.get("tenant_id")
        evaluation = state.get("retrieval_evaluation", {})
        retrieval_results = state.get("retrieval_results", [])

        conversation_history = state.get("conversation_history", [])
        conversation_summary = state.get("conversation_summary", "")

        # Never generate an answer unless evaluation succeeded.
        if (
            not isinstance(evaluation, dict)
            or evaluation.get("evaluation_status") != "success"
            or evaluation.get("is_sufficient") is not True
        ):
            return {
                "error": (
                    "Answer generation requires sufficient verified context."
                )
            }

        try:
            result = answer_generation_service.generate(
                db,
                question,
                tenant_id=tenant_id,
                retrieval_results=retrieval_results,
                conversation_history=conversation_history,
                conversation_summary=conversation_summary,
            )

            if not isinstance(result, dict):
                raise ValueError(
                    "Answer generation returned an invalid response."
                )

            answer = result.get("answer")
            citations = result.get("citations")

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Generated answer is empty.")

            if not isinstance(citations, list) or not citations:
                raise ValueError("Generated answer has no verified citations.")

            return {
                "agent_output": {
                    "status": "answered",
                    "message": answer,
                    "citations": citations,
                    "retrieval_metadata": state.get(
                        "retrieval_metadata",
                        {},
                    ),
                    "retrieval_evaluation": evaluation,
                },
                "error": None,
            }

        except Exception:
            logger.exception("Answer generation node failed")

            return {
                "error": "Grounded answer generation failed."
            }

    return answer_generation_node
