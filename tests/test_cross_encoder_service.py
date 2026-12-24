import pytest

from backend.services.cross_encoder_service import CrossEncoderService


class FakeCrossEncoder:
    """Fake Cross-Encoder model for unit testing."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.received_pairs = []

    def predict(
        self,
        pairs,
        batch_size=16,
        show_progress_bar=False,
    ):
        self.received_pairs = pairs
        return self.scores


def make_candidate(
    chunk_id: int,
    text: str,
    tenant_id: str = "tenant-1",
    rrf_score: float = 0.03,
) -> dict:
    return {
        "id": f"chunk-{chunk_id}",
        "rrf_score": rrf_score,
        "payload": {
            "chunk_id": chunk_id,
            "document_id": 100,
            "tenant_id": tenant_id,
            "text": text,
        },
    }


def make_fusion_response(
    candidates: list[dict] | None = None,
) -> dict:
    return {
        "query": "What is machine learning?",
        "tenant_id": "tenant-1",
        "results": candidates or [],
    }


def test_rerank_sorts_candidates_by_cross_encoder_score():
    model = FakeCrossEncoder([0.20, 0.95, 0.60])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [
            make_candidate(1, "Machine learning is a field of AI."),
            make_candidate(2, "Machine learning learns patterns from data."),
            make_candidate(3, "Python is a programming language."),
        ]
    )

    result = service.rerank(response, top_k=3)

    assert result["result_count"] == 3
    assert result["results"][0]["payload"]["chunk_id"] == 2
    assert result["results"][1]["payload"]["chunk_id"] == 3
    assert result["results"][2]["payload"]["chunk_id"] == 1


def test_rerank_assigns_rank_numbers():
    model = FakeCrossEncoder([0.40, 0.90])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [
            make_candidate(1, "First document"),
            make_candidate(2, "Second document"),
        ]
    )

    result = service.rerank(response, top_k=2)

    assert result["results"][0]["rerank_rank"] == 1
    assert result["results"][1]["rerank_rank"] == 2


def test_rerank_respects_top_k():
    model = FakeCrossEncoder([0.20, 0.90, 0.70])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [
            make_candidate(1, "Document one"),
            make_candidate(2, "Document two"),
            make_candidate(3, "Document three"),
        ]
    )

    result = service.rerank(response, top_k=2)

    assert result["result_count"] == 2
    assert len(result["results"]) == 2


def test_rerank_preserves_original_rrf_score():
    model = FakeCrossEncoder([0.90])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [make_candidate(1, "Machine learning", rrf_score=0.045)]
    )

    result = service.rerank(response)

    assert result["results"][0]["rrf_score"] == 0.045
    assert result["results"][0]["cross_encoder_score"] == 0.90


def test_rerank_passes_query_and_document_text_to_model():
    model = FakeCrossEncoder([0.90])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [make_candidate(1, "Machine learning uses training data.")]
    )

    service.rerank(response)

    assert model.received_pairs == [
        (
            "What is machine learning?",
            "Machine learning uses training data.",
        )
    ]


def test_rerank_rejects_cross_tenant_candidate():
    model = FakeCrossEncoder([0.90])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [
            make_candidate(
                1,
                "Another tenant's document",
                tenant_id="tenant-2",
            )
        ]
    )

    with pytest.raises(ValueError, match="Cross-tenant"):
        service.rerank(response)


def test_rerank_returns_empty_results_for_empty_candidates():
    model = FakeCrossEncoder([])
    service = CrossEncoderService(model=model)

    result = service.rerank(make_fusion_response())

    assert result["candidate_count"] == 0
    assert result["result_count"] == 0
    assert result["results"] == []


def test_rerank_rejects_empty_query():
    model = FakeCrossEncoder([])
    service = CrossEncoderService(model=model)

    response = make_fusion_response()
    response["query"] = " "

    with pytest.raises(ValueError, match="Query"):
        service.rerank(response)


def test_rerank_rejects_invalid_top_k():
    model = FakeCrossEncoder([])
    service = CrossEncoderService(model=model)

    response = make_fusion_response([make_candidate(1, "Some document")])

    with pytest.raises(ValueError, match="top_k"):
        service.rerank(response, top_k=0)


def test_rerank_deduplicates_chunk_ids():
    model = FakeCrossEncoder([0.80])
    service = CrossEncoderService(model=model)

    response = make_fusion_response(
        [
            make_candidate(1, "Machine learning document"),
            make_candidate(1, "Duplicate machine learning document"),
        ]
    )

    result = service.rerank(response)

    assert result["candidate_count"] == 1
    assert result["result_count"] == 1


def test_model_is_loaded_lazily():
    created_models = []

    def fake_factory(model_name, device):
        created_models.append((model_name, device))
        return FakeCrossEncoder([0.90])

    service = CrossEncoderService(model_factory=fake_factory)

    assert created_models == []

    response = make_fusion_response([make_candidate(1, "Machine learning document")])
    service.rerank(response)

    assert len(created_models) == 1
    assert created_models[0][1] == "cpu"


def test_rerank_rejects_non_finite_model_score():
    model = FakeCrossEncoder([float("nan")])
    service = CrossEncoderService(model=model)

    response = make_fusion_response([make_candidate(1, "Machine learning document")])

    with pytest.raises(ValueError, match="non-finite"):
        service.rerank(response)
