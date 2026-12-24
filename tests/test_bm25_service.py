from types import SimpleNamespace

import pytest

import backend.services.bm25_service as bm25_module
from backend.services.bm25_service import BM25Service


@pytest.fixture
def sample_chunks():
    return [
        SimpleNamespace(
            id=101,
            document_id=10,
            chunk_index=0,
            tenant_id="tenant_a",
            content="FastAPI is a Python web framework.",
        ),
        SimpleNamespace(
            id=102,
            document_id=10,
            chunk_index=1,
            tenant_id="tenant_a",
            content="Qdrant is a vector database.",
        ),
        SimpleNamespace(
            id=103,
            document_id=11,
            chunk_index=0,
            tenant_id="tenant_a",
            content="FastAPI supports building API servers.",
        ),
    ]


@pytest.fixture
def bm25_service():
    return BM25Service()


def test_bm25_returns_keyword_relevant_chunks(
    bm25_service,
    sample_chunks,
    monkeypatch,
):
    monkeypatch.setattr(
        bm25_module,
        "get_tenant_document_chunks",
        lambda db, *, tenant_id: sample_chunks,
    )

    results = bm25_service.search(
        db=None,
        query="FastAPI Python",
        tenant_id="tenant_a",
        top_k=5,
    )

    assert len(results) >= 1

    # The first result should contain the strongest matching terms.
    assert results[0]["payload"]["chunk_id"] == 101

    assert results[0]["payload"]["tenant_id"] == "tenant_a"
    assert results[0]["score"] > 0


def test_bm25_respects_top_k(
    bm25_service,
    sample_chunks,
    monkeypatch,
):
    monkeypatch.setattr(
        bm25_module,
        "get_tenant_document_chunks",
        lambda db, *, tenant_id: sample_chunks,
    )

    results = bm25_service.search(
        db=None,
        query="FastAPI",
        tenant_id="tenant_a",
        top_k=1,
    )

    assert len(results) <= 1


def test_bm25_passes_tenant_id_to_repository(
    bm25_service,
    sample_chunks,
    monkeypatch,
):
    received_arguments = {}

    def fake_get_chunks(db, *, tenant_id):
        received_arguments["tenant_id"] = tenant_id
        return sample_chunks

    monkeypatch.setattr(
        bm25_module,
        "get_tenant_document_chunks",
        fake_get_chunks,
    )

    bm25_service.search(
        db=None,
        query="FastAPI",
        tenant_id="tenant_a",
    )

    assert received_arguments["tenant_id"] == "tenant_a"


def test_bm25_rejects_empty_query(bm25_service):
    with pytest.raises(ValueError, match="query cannot be empty"):
        bm25_service.search(
            db=None,
            query=" ",
            tenant_id="tenant_a",
        )


def test_bm25_rejects_empty_tenant(bm25_service):
    with pytest.raises(ValueError, match="tenant_id cannot be empty"):
        bm25_service.search(
            db=None,
            query="FastAPI",
            tenant_id=" ",
        )


def test_bm25_rejects_invalid_top_k(bm25_service):
    with pytest.raises(ValueError, match="top_k"):
        bm25_service.search(
            db=None,
            query="FastAPI",
            tenant_id="tenant_a",
            top_k=0,
        )


def test_bm25_returns_empty_when_no_chunks(
    bm25_service,
    monkeypatch,
):
    monkeypatch.setattr(
        bm25_module,
        "get_tenant_document_chunks",
        lambda db, *, tenant_id: [],
    )

    results = bm25_service.search(
        db=None,
        query="FastAPI",
        tenant_id="tenant_a",
    )

    assert results == []


def test_bm25_returns_empty_when_no_keyword_matches(
    bm25_service,
    sample_chunks,
    monkeypatch,
):
    monkeypatch.setattr(
        bm25_module,
        "get_tenant_document_chunks",
        lambda db, *, tenant_id: sample_chunks,
    )

    results = bm25_service.search(
        db=None,
        query="Kubernetes",
        tenant_id="tenant_a",
    )

    assert results == []
