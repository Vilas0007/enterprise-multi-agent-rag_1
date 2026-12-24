from unittest.mock import Mock

import pytest

from backend.services.advanced_retrieval_pipeline import (
    AdvancedRetrievalPipeline,
)


class FakeQueryRewriteService:
    def rewrite(self, query, *, tenant_id):
        return {
            "original_query": query,
            "rewritten_query": "Explain machine learning prediction errors.",
            "tenant_id": tenant_id,
            "was_rewritten": True,
            "rewrite_status": "success",
        }


class FakeHybridRetrievalService:
    def __init__(self):
        self.received_query = None

    def search(
        self,
        db,
        query,
        *,
        tenant_id,
        top_k,
        candidate_multiplier,
    ):
        self.received_query = query

        return {
            "query": query,
            "tenant_id": tenant_id,
            "top_k": top_k,
            "candidate_count": 2,
            "vector_results": [],
            "keyword_results": [],
            "candidates": [],
        }


class FakeRRFService:
    def fuse(self, hybrid_response, *, top_k, rrf_k):
        return {
            "query": hybrid_response["query"],
            "tenant_id": hybrid_response["tenant_id"],
            "candidate_count": 2,
            "result_count": 2,
            "results": [
                {
                    "id": "chunk-1",
                    "payload": {
                        "chunk_id": 1,
                        "tenant_id": hybrid_response["tenant_id"],
                        "text": "Machine learning uses training data.",
                    },
                    "rrf_score": 0.03,
                },
                {
                    "id": "chunk-2",
                    "payload": {
                        "chunk_id": 2,
                        "tenant_id": hybrid_response["tenant_id"],
                        "text": "Prediction errors can result from overfitting.",
                    },
                    "rrf_score": 0.02,
                },
            ],
        }


class FakeMMRService:
    def search(self, fused_response, *, top_k, lambda_mult):
        return {
            "tenant_id": fused_response["tenant_id"],
            "top_k": top_k,
            "lambda_mult": lambda_mult,
            "candidate_count": len(fused_response["results"]),
            "result_count": len(fused_response["results"]),
            "results": fused_response["results"],
        }


class FakeCrossEncoderService:
    def __init__(self):
        self.received_query = None

    def rerank(self, fusion_response, top_k=5):
        self.received_query = fusion_response["query"]

        results = fusion_response["results"][:top_k]

        for rank, result in enumerate(results, start=1):
            result["cross_encoder_score"] = 0.9
            result["rerank_rank"] = rank

        return {
            "query": fusion_response["query"],
            "tenant_id": fusion_response["tenant_id"],
            "candidate_count": len(fusion_response["results"]),
            "result_count": len(results),
            "results": results,
        }


def make_pipeline(
    rewrite_service=None,
    hybrid_service=None,
    rrf_service=None,
    mmr_service=None,
    cross_encoder_service=None,
):
    return AdvancedRetrievalPipeline(
        query_rewrite_service=(rewrite_service or FakeQueryRewriteService()),
        hybrid_retrieval_service=(hybrid_service or FakeHybridRetrievalService()),
        rrf_service=rrf_service or FakeRRFService(),
        mmr_service=mmr_service or FakeMMRService(),
        cross_encoder_service=(cross_encoder_service or FakeCrossEncoderService()),
    )


def test_pipeline_returns_final_results():
    pipeline = make_pipeline()

    result = pipeline.search(
        Mock(),
        "ML prediction errors",
        tenant_id="tenant-1",
        top_k=2,
    )

    assert result["tenant_id"] == "tenant-1"
    assert result["final_result_count"] == 2
    assert len(result["results"]) == 2


def test_pipeline_preserves_original_and_rewritten_queries():
    pipeline = make_pipeline()

    result = pipeline.search(
        Mock(),
        "ML prediction errors",
        tenant_id="tenant-1",
    )

    assert result["original_query"] == "ML prediction errors"
    assert result["rewritten_query"] == "Explain machine learning prediction errors."


def test_pipeline_uses_rewritten_query_for_hybrid_search():
    hybrid_service = FakeHybridRetrievalService()
    pipeline = make_pipeline(hybrid_service=hybrid_service)

    pipeline.search(
        Mock(),
        "ML prediction errors",
        tenant_id="tenant-1",
    )

    assert (
        hybrid_service.received_query == "Explain machine learning prediction errors."
    )


def test_pipeline_passes_rewritten_query_to_cross_encoder():
    cross_encoder = FakeCrossEncoderService()
    pipeline = make_pipeline(cross_encoder_service=cross_encoder)

    pipeline.search(
        Mock(),
        "ML prediction errors",
        tenant_id="tenant-1",
    )

    assert cross_encoder.received_query == "Explain machine learning prediction errors."


def test_pipeline_returns_empty_results():
    class EmptyRRFService:
        def fuse(self, hybrid_response, *, top_k, rrf_k):
            return {
                "tenant_id": hybrid_response["tenant_id"],
                "query": hybrid_response["query"],
                "candidate_count": 0,
                "result_count": 0,
                "results": [],
            }

    pipeline = make_pipeline(rrf_service=EmptyRRFService())

    result = pipeline.search(
        Mock(),
        "ML prediction errors",
        tenant_id="tenant-1",
    )

    assert result["final_result_count"] == 0
    assert result["results"] == []


def test_pipeline_rejects_empty_query():
    pipeline = make_pipeline()

    with pytest.raises(ValueError, match="query"):
        pipeline.search(
            Mock(),
            "",
            tenant_id="tenant-1",
        )


def test_pipeline_rejects_empty_tenant():
    pipeline = make_pipeline()

    with pytest.raises(ValueError, match="tenant_id"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id=" ",
        )


def test_pipeline_rejects_invalid_top_k():
    pipeline = make_pipeline()

    with pytest.raises(ValueError, match="top_k"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
            top_k=0,
        )


def test_pipeline_rejects_invalid_candidate_multiplier():
    pipeline = make_pipeline()

    with pytest.raises(ValueError, match="candidate_multiplier"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
            candidate_multiplier=0,
        )


def test_pipeline_rejects_invalid_rrf_k():
    pipeline = make_pipeline()

    with pytest.raises(ValueError, match="rrf_k"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
            rrf_k=0,
        )


def test_pipeline_rejects_cross_tenant_hybrid_response():
    class WrongTenantHybridService:
        def search(
            self,
            db,
            query,
            *,
            tenant_id,
            top_k,
            candidate_multiplier,
        ):
            return {
                "tenant_id": "tenant-2",
                "candidate_count": 0,
                "vector_results": [],
                "keyword_results": [],
            }

    pipeline = make_pipeline(hybrid_service=WrongTenantHybridService())

    with pytest.raises(ValueError, match="Hybrid retrieval"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
        )


def test_pipeline_rejects_cross_tenant_rrf_response():
    class WrongTenantRRFService:
        def fuse(self, hybrid_response, *, top_k, rrf_k):
            return {
                "tenant_id": "tenant-2",
                "query": hybrid_response["query"],
                "candidate_count": 0,
                "results": [],
            }

    pipeline = make_pipeline(rrf_service=WrongTenantRRFService())

    with pytest.raises(ValueError, match="RRF"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
        )


def test_pipeline_rejects_cross_tenant_mmr_response():
    class WrongTenantMMRService:
        def search(self, fused_response, *, top_k, lambda_mult):
            return {
                "tenant_id": "tenant-2",
                "candidate_count": 0,
                "result_count": 0,
                "results": [],
            }

    pipeline = make_pipeline(mmr_service=WrongTenantMMRService())

    with pytest.raises(ValueError, match="MMR"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
        )


def test_pipeline_rejects_cross_tenant_cross_encoder_response():
    class WrongTenantCrossEncoder:
        def rerank(self, fusion_response, top_k=5):
            return {
                "tenant_id": "tenant-2",
                "candidate_count": 0,
                "result_count": 0,
                "results": [],
            }

    pipeline = make_pipeline(cross_encoder_service=WrongTenantCrossEncoder())

    with pytest.raises(ValueError, match="Cross-Encoder"):
        pipeline.search(
            Mock(),
            "Explain RAG",
            tenant_id="tenant-1",
        )
