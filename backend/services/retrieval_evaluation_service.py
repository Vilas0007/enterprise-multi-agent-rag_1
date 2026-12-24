"""Service for evaluating retrieved document context."""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


class RetrievalEvaluationService:
    """Evaluate retrieval relevance and context sufficiency."""

    def __init__(self, llm: Any | None = None) -> None:
        # Inject a mock LLM during unit testing.
        self.llm = llm

    def _get_llm(self) -> Any:
        """Create the configured LLM only when evaluation is needed."""

        if self.llm is None:
            from langchain_openai import ChatOpenAI

            from backend.core.config import settings

            if not settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured.")

            self.llm = ChatOpenAI(
                model="gpt-4.1-mini",
                temperature=0,
                api_key=settings.openai_api_key,
                timeout=20,
                max_retries=1,
            )

        return self.llm

    @staticmethod
    def _validate_inputs(
        question: str,
        retrieved_results: list[dict[str, Any]],
        tenant_id: str,
    ) -> None:
        """Validate the question, tenant, and retrieved chunks."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        if not isinstance(retrieved_results, list):
            raise ValueError("Retrieved results must be a list.")

        for result in retrieved_results:
            if not isinstance(result, dict):
                raise ValueError("Invalid retrieved result.")

            payload = result.get("payload")

            if not isinstance(payload, dict):
                raise ValueError("Retrieved result has an invalid payload.")

            # Fail closed: never evaluate a chunk without tenant ownership.
            if payload.get("tenant_id") != tenant_id:
                raise ValueError("Retrieved chunk has an invalid tenant.")

            text = payload.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Retrieved chunk has no valid text.")

    @staticmethod
    def _parse_response(content: Any) -> dict[str, Any]:
        """Parse and validate the LLM's JSON response."""

        if not isinstance(content, str):
            raise ValueError("LLM response must be a string.")

        data = json.loads(content.strip())

        if not isinstance(data, dict):
            raise ValueError("LLM response must be a JSON object.")

        score = data.get("relevance_score")
        sufficient = data.get("is_sufficient")
        reasoning = data.get("reasoning")

        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("Invalid relevance score.")

        score = float(score)

        if not 0.0 <= score <= 1.0:
            raise ValueError("Relevance score must be between 0 and 1.")

        if not isinstance(sufficient, bool):
            raise ValueError("is_sufficient must be a boolean.")

        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValueError("Evaluation reasoning cannot be empty.")

        return {
            "relevance_score": score,
            "is_sufficient": sufficient,
            "reasoning": reasoning.strip()[:1000],
        }

    def evaluate(
        self,
        question: str,
        retrieved_results: list[dict[str, Any]],
        *,
        tenant_id: str,
    ) -> dict[str, Any]:
        """Evaluate retrieved chunks and safely handle LLM failures."""

        self._validate_inputs(question, retrieved_results, tenant_id)

        original_question = question.strip()

        if not retrieved_results:
            return {
                "tenant_id": tenant_id,
                "relevance_score": 0.0,
                "is_sufficient": False,
                "reasoning": "No document chunks were retrieved.",
                "evaluation_status": "no_results",
                "evaluated_chunks": 0,
            }

        # Limit evaluation input to control token usage.
        excerpts = []

        for index, result in enumerate(retrieved_results[:5], start=1):
            chunk_text = result["payload"]["text"].strip()

            excerpts.append(
                {
                    "chunk_number": index,
                    "text": chunk_text[:2000],
                }
            )

        system_prompt = """
You are an enterprise RAG retrieval evaluator.

Evaluate whether the retrieved document chunks are relevant
to the user's question and whether they provide sufficient
context to answer it.

Rules:
1. Evaluate only the supplied question and document excerpts.
2. Do not invent facts.
3. A high relevance score means the excerpts directly relate
   to the question.
4. Sufficient means the excerpts contain enough information
   to answer the question.
5. Return only valid JSON.

Required JSON format:
{
    "relevance_score": 0.0,
    "is_sufficient": false,
    "reasoning": "Brief explanation"
}

relevance_score must be between 0.0 and 1.0.
is_sufficient must be true or false.
"""

        human_prompt = (
            f"Question:\n{original_question}\n\n"
            f"Retrieved document excerpts:\n"
            f"{json.dumps(excerpts, ensure_ascii=False)}"
        )

        try:
            llm = self._get_llm()

            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=human_prompt),
                ]
            )

            parsed = self._parse_response(response.content)

            return {
                "tenant_id": tenant_id,
                **parsed,
                "evaluation_status": "success",
                "evaluated_chunks": len(excerpts),
            }

        except Exception:
            logger.exception("Retrieval evaluation failed.")

            return {
                "tenant_id": tenant_id,
                "relevance_score": 0.0,
                "is_sufficient": False,
                "reasoning": (
                    "Evaluation could not be completed. "
                    "Treat retrieved context as unverified."
                ),
                "evaluation_status": "fallback",
                "evaluated_chunks": len(excerpts),
            }
