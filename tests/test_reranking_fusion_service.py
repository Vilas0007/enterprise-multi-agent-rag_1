import pytest

from backend.services.reranking_fusion_service import (
    ReciprocalRankFusionService,
)


@pytest.fixture
def hybrid_response():
    return {
        "tenant_id": "tenant_a",
        "vector_results": [
            {
                "id": "chunk-101",
                "score": 0.95,
                "payload": {
                    "chunk_id": 101,
                    "tenant_id": "tenant_a",
                    "text": "Employee leave policy",
                },
            },
            {
                "id": "chunk-102",
                "score": 0.85,
                "payload": {
                    "chunk_id": 102,
                    "tenant_id": "tenant_a",
                    "text": "Annual leave details",
                },
            },
        ],
        "keyword_results": [
            {
                "id": "chunk-102",
                "score": 5.5,
                "payload": {
                    "chunk_id": 102,
                    "tenant_id": "tenant_a",
                    "text": "Annual leave details",
                },
            },
            {
                "id": "chunk-103",
                "score": 3.5,
                "payload": {
                    "chunk_id": 103,
                    "tenant_id": "tenant_a",
                    "text": "Leave application process",
                },
            },
        ],
    }


def test_rrf_combines_both_rankings(hybrid_response):
    service = ReciprocalRankFusionService()

    response = service.fuse(hybrid_response)

    assert response["candidate_count"] == 3
    assert response["result_count"] == 3


def test_rrf_merges_duplicate_chunks(hybrid_response):
    service = ReciprocalRankFusionService()

    response = service.fuse(hybrid_response)

    chunk_102 = next(
        item for item in response["results"] if item["payload"]["chunk_id"] == 102
    )

    assert chunk_102["vector_rank"] == 2
    assert chunk_102["keyword_rank"] == 1
    assert chunk_102["retrieval_sources"] == ["vector", "keyword"]


def test_rrf_uses_rank_positions(hybrid_response):
    service = ReciprocalRankFusionService()

    response = service.fuse(hybrid_response)

    chunk_102 = next(
        item for item in response["results"] if item["payload"]["chunk_id"] == 102
    )

    expected_score = (1 / 62) + (1 / 61)

    assert chunk_102["rrf_score"] == pytest.approx(expected_score)


def test_rrf_preserves_original_scores(hybrid_response):
    service = ReciprocalRankFusionService()

    response = service.fuse(hybrid_response)

    chunk_102 = next(
        item for item in response["results"] if item["payload"]["chunk_id"] == 102
    )

    assert chunk_102["vector_score"] == 0.85
    assert chunk_102["keyword_score"] == 5.5


def test_rrf_respects_top_k(hybrid_response):
    service = ReciprocalRankFusionService()

    response = service.fuse(
        hybrid_response,
        top_k=2,
    )

    assert response["result_count"] == 2


def test_rrf_keeps_keyword_only_chunks(hybrid_response):
    service = ReciprocalRankFusionService()

    response = service.fuse(hybrid_response)

    chunk_103 = next(
        item for item in response["results"] if item["payload"]["chunk_id"] == 103
    )

    assert chunk_103["vector_score"] is None
    assert chunk_103["keyword_score"] == 3.5
    assert chunk_103["vector_rank"] is None


def test_rrf_rejects_invalid_top_k(hybrid_response):
    service = ReciprocalRankFusionService()

    with pytest.raises(ValueError):
        service.fuse(hybrid_response, top_k=0)


def test_rrf_rejects_cross_tenant_results(hybrid_response):
    service = ReciprocalRankFusionService()

    hybrid_response["vector_results"][0]["payload"]["tenant_id"] = "tenant_b"

    with pytest.raises(ValueError, match="Cross-tenant"):
        service.fuse(hybrid_response)


def test_rrf_rejects_invalid_weights(hybrid_response):
    service = ReciprocalRankFusionService()

    with pytest.raises(ValueError):
        service.fuse(
            hybrid_response,
            vector_weight=-1,
        )
