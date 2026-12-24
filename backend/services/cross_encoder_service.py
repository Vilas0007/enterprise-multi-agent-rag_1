from collections.abc import Callable
from math import isfinite
from numbers import Real
from typing import Any


class CrossEncoderService:
    """Rerank hybrid retrieval candidates using a Cross-Encoder model."""

    def __init__(
        self,
        model: Any | None = None,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 16,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        self.model = model
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model_factory = model_factory

    def _get_model(self) -> Any:
        """Load the model only when real inference is required."""
        if self.model is not None:
            return self.model

        if self.model_factory is not None:
            self.model = self.model_factory(
                self.model_name,
                device=self.device,
            )
        else:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(
                self.model_name,
                device=self.device,
            )

        return self.model

    @staticmethod
    def _validate_input(
        fusion_response: dict[str, Any],
        top_k: int,
    ) -> tuple[str, str, list[dict[str, Any]]]:
        """Validate the RRF response and return its required fields."""
        if not isinstance(fusion_response, dict):
            raise ValueError("Fusion response must be a dictionary.")

        query = fusion_response.get("query")
        tenant_id = fusion_response.get("tenant_id")
        candidates = fusion_response.get("results")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Tenant ID cannot be empty.")

        if not isinstance(candidates, list):
            raise ValueError("Fusion results must be a list.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        return query.strip(), tenant_id, candidates

    def rerank(
        self,
        fusion_response: dict[str, Any],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Rerank RRF candidates using Cross-Encoder relevance scores."""
        query, tenant_id, candidates = self._validate_input(
            fusion_response,
            top_k,
        )

        if not candidates:
            return {
                "query": query,
                "tenant_id": tenant_id,
                "model_name": self.model_name,
                "candidate_count": 0,
                "result_count": 0,
                "results": [],
            }

        valid_candidates: list[dict[str, Any]] = []
        pairs: list[tuple[str, str]] = []
        seen_chunk_ids: set[str] = set()

        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError("Every candidate must be a dictionary.")

            payload = candidate.get("payload")

            if not isinstance(payload, dict):
                raise ValueError("Candidate payload must be a dictionary.")

            candidate_tenant = payload.get("tenant_id")

            if candidate_tenant != tenant_id:
                raise ValueError("Cross-tenant candidate detected.")

            chunk_id = payload.get("chunk_id")
            document_text = payload.get("text")

            if chunk_id is None:
                raise ValueError("Candidate is missing chunk_id.")

            if not isinstance(document_text, str) or not document_text.strip():
                raise ValueError("Candidate text cannot be empty.")

            chunk_id = str(chunk_id)

            if chunk_id in seen_chunk_ids:
                continue

            seen_chunk_ids.add(chunk_id)
            valid_candidates.append(candidate)
            pairs.append((query, document_text))

        if not valid_candidates:
            return {
                "query": query,
                "tenant_id": tenant_id,
                "model_name": self.model_name,
                "candidate_count": 0,
                "result_count": 0,
                "results": [],
            }

        model = self._get_model()

        raw_scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        if isinstance(raw_scores, Real):
            scores = [float(raw_scores)]
        else:
            scores = [float(score) for score in raw_scores]

        if len(scores) != len(valid_candidates):
            raise ValueError("Model returned an unexpected number of scores.")

        reranked_results: list[dict[str, Any]] = []

        for candidate, score in zip(valid_candidates, scores):
            if not isfinite(score):
                raise ValueError("Model returned a non-finite score.")

            result = candidate.copy()
            result["cross_encoder_score"] = score
            reranked_results.append(result)

        reranked_results.sort(
            key=lambda item: item["cross_encoder_score"],
            reverse=True,
        )

        selected_results = reranked_results[:top_k]

        for rank, result in enumerate(selected_results, start=1):
            result["rerank_rank"] = rank

        return {
            "query": query,
            "tenant_id": tenant_id,
            "model_name": self.model_name,
            "candidate_count": len(valid_candidates),
            "result_count": len(selected_results),
            "results": selected_results,
        }
