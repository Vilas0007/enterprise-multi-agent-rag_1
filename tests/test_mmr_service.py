import pytest

from backend.services.mmr_service import MMRService


class FakeEmbeddingService:
    """Return predictable vectors for automated tests."""

    def embed_query(self, query):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        vectors = {
            "Chunk A": [1.0, 0.0],
            "Chunk B": [0.99, 0.01],
            "Chunk C": [0.0, 1.0],
        }

        return [vectors[text] for text in texts]


@pytest.fixture
def mmr_service():
    return MMRService(embedding_service=FakeEmbeddingService())


@pytest.fixture
def fused_response():
    return {
        "tenant_id": "tenant_a",
        "query": "Find relevant information",
        "results": [
            {
                "id": "point-101",
                "payload": {
                    "chunk_id": 101,
                    "tenant_id": "tenant_a",
                    "text": "Chunk A",
                },
                "rrf_score": 0.03,
            },
            {
                "id": "point-102",
                "payload": {
                    "chunk_id": 102,
                    "tenant_id": "tenant_a",
                    "text": "Chunk B",
                },
                "rrf_score": 0.02,
            },
            {
                "id": "point-103",
                "payload": {
                    "chunk_id": 103,
                    "tenant_id": "tenant_a",
                    "text": "Chunk C",
                },
                "rrf_score": 0.01,
            },
        ],
    }


def test_mmr_returns_requested_number_of_results(
    mmr_service,
    fused_response,
):
    result = mmr_service.search(
        fused_response,
        top_k=2,
    )

    assert result["result_count"] == 2
    assert len(result["results"]) == 2


def test_mmr_selects_relevant_first_chunk(
    mmr_service,
    fused_response,
):
    result = mmr_service.search(
        fused_response,
        top_k=1,
    )

    assert result["results"][0]["payload"]["chunk_id"] == 101


def test_mmr_promotes_diverse_chunks(
    mmr_service,
    fused_response,
):
    result = mmr_service.search(
        fused_response,
        top_k=2,
        lambda_mult=0.3,
    )

    selected_ids = [item["payload"]["chunk_id"] for item in result["results"]]

    assert 101 in selected_ids
    assert 103 in selected_ids


def test_mmr_returns_scoring_information(
    mmr_service,
    fused_response,
):
    result = mmr_service.search(fused_response)

    first_result = result["results"][0]

    assert "mmr_score" in first_result
    assert "relevance_score" in first_result
    assert "diversity_score" in first_result


def test_mmr_returns_empty_results_for_empty_candidates(
    mmr_service,
):
    response = {
        "tenant_id": "tenant_a",
        "query": "Find information",
        "results": [],
    }

    result = mmr_service.search(response)

    assert result["candidate_count"] == 0
    assert result["results"] == []


def test_mmr_rejects_invalid_lambda(
    mmr_service,
    fused_response,
):
    with pytest.raises(ValueError, match="lambda_mult"):
        mmr_service.search(
            fused_response,
            lambda_mult=1.5,
        )


def test_mmr_rejects_invalid_top_k(
    mmr_service,
    fused_response,
):
    with pytest.raises(ValueError, match="top_k"):
        mmr_service.search(
            fused_response,
            top_k=0,
        )


def test_mmr_rejects_cross_tenant_candidates(
    mmr_service,
    fused_response,
):
    fused_response["results"][0]["payload"]["tenant_id"] = "tenant_b"

    with pytest.raises(ValueError, match="Cross-tenant"):
        mmr_service.search(fused_response)


def test_mmr_removes_duplicate_chunks(
    mmr_service,
    fused_response,
):
    fused_response["results"].append(fused_response["results"][0])

    result = mmr_service.search(
        fused_response,
        top_k=5,
    )

    chunk_ids = [item["payload"]["chunk_id"] for item in result["results"]]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert result["candidate_count"] == 3


def test_mmr_rejects_empty_query(
    mmr_service,
    fused_response,
):
    fused_response["query"] = " "

    with pytest.raises(ValueError, match="query"):
        mmr_service.search(fused_response)
