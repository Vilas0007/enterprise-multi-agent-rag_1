
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage


class QueryRewriteService:
    """Rewrite unclear queries and generate corrective search queries."""

    def __init__(
        self,
        llm: Any | None = None,
    ) -> None:
        # Inject an LLM for testing or production.
        self.llm = llm

    def _get_llm(self) -> Any:
        """Create the configured OpenAI chat model when needed."""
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

    def rewrite(
        self,
        query: str,
        *,
        tenant_id: str,
    ) -> dict[str, Any]:
        """Rewrite a query and safely fall back to the original query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        original_query = query.strip()

        system_prompt = (
            "You are a search query rewriting assistant. "
            "Rewrite the user's question into one clear, standalone "
            "search query that improves document retrieval. "
            "Preserve the original intent and important technical terms. "
            "Do not answer the question. "
            "Do not add facts that were not provided. "
            "Return only the rewritten query."
        )

        try:
            llm = self._get_llm()

            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=original_query),
                ]
            )

            rewritten_query = response.content

            if not isinstance(rewritten_query, str):
                raise ValueError("LLM returned an invalid response.")

            rewritten_query = rewritten_query.strip()

            if not rewritten_query:
                raise ValueError("LLM returned an empty query.")

            if len(rewritten_query) > 1000:
                raise ValueError("Rewritten query is too long.")

            return {
                "original_query": original_query,
                "rewritten_query": rewritten_query,
                "tenant_id": tenant_id,
                "was_rewritten": rewritten_query != original_query,
                "rewrite_status": "success",
            }

        except Exception:
            return {
                "original_query": original_query,
                "rewritten_query": original_query,
                "tenant_id": tenant_id,
                "was_rewritten": False,
                "rewrite_status": "fallback",
            }

    def correct_query(
        self,
        query: str,
        correction_reason: str,
        *,
        tenant_id: str,
    ) -> dict[str, Any]:
        """
        Generate a better search query using retrieval evaluator feedback.

        This is different from the initial query rewrite:
        it focuses on evidence that the previous retrieval missed.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(correction_reason, str)
            or not correction_reason.strip()
        ):
            raise ValueError("Correction reason cannot be empty.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty.")

        original_query = query.strip()
        missing_evidence = correction_reason.strip()

        system_prompt = (
            "You are a corrective search query generation assistant. "
            "A previous document retrieval attempt did not find "
            "sufficient evidence to answer the user's question. "
            "Generate one improved standalone search query. "
            "Use the evaluator feedback to focus on missing evidence. "
            "Preserve the original question's intent. "
            "Include relevant concepts and terminology from the "
            "original query and evaluator feedback. "
            "Do not answer the question. "
            "Do not invent facts or assume information that was "
            "not provided. "
            "Return only the corrected search query."
        )

        human_message = (
            f"Current search query:\n{original_query}\n\n"
            f"Missing evidence reported by evaluator:\n"
            f"{missing_evidence}"
        )

        try:
            llm = self._get_llm()

            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=human_message),
                ]
            )

            corrected_query = response.content

            if not isinstance(corrected_query, str):
                raise ValueError("LLM returned an invalid response.")

            corrected_query = corrected_query.strip()

            if not corrected_query:
                raise ValueError("LLM returned an empty query.")

            if len(corrected_query) > 1000:
                raise ValueError("Corrected query is too long.")

            return {
                "original_query": original_query,
                "corrected_query": corrected_query,
                "correction_reason": missing_evidence,
                "tenant_id": tenant_id,
                "was_corrected": corrected_query != original_query,
                "correction_status": "success",
            }

        except Exception:
            # Do not silently retry the same query.
            # The caller can stop the correction cycle safely.
            return {
                "original_query": original_query,
                "corrected_query": original_query,
                "correction_reason": missing_evidence,
                "tenant_id": tenant_id,
                "was_corrected": False,
                "correction_status": "fallback",
            }
