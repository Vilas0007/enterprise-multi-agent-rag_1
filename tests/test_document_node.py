
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from backend.agents.document_node import create_document_node


TENANT_ID = "tenant-123"


def make_document():
    return SimpleNamespace(
        id=1,
        filename="company_policy.pdf",
        stored_name="private_internal_filename.pdf",
        size_bytes=1024,
        content_type="application/pdf",
        ingestion_status="completed",
        created_at=datetime.now(timezone.utc),
    )


def make_state(question="Show my documents", permissions=None):
    if permissions is None:
        permissions = ["documents:read"]

    return {
        "question": question,
        "tenant_id": TENANT_ID,
        "permissions": permissions,
    }


def patch_repository(monkeypatch, return_value=None, side_effect=None):
    repository = Mock(
        return_value=return_value,
        side_effect=side_effect,
    )

    monkeypatch.setattr(
        "backend.agents.document_node.list_tenant_documents",
        repository,
    )

    return repository


def test_document_node_lists_tenant_documents(monkeypatch):
    repository = patch_repository(
        monkeypatch,
        return_value=[make_document()],
    )

    node = create_document_node(db=Mock())
    result = node(make_state())

    output = result["agent_output"]

    assert output["status"] == "success"
    assert len(output["documents"]) == 1
    assert output["documents"][0]["filename"] == "company_policy.pdf"
    assert "stored_name" not in output["documents"][0]

    repository.assert_called_once_with(
        repository.call_args.args[0],
        tenant_id=TENANT_ID,
        limit=50,
        offset=0,
    )


def test_document_node_denies_missing_permission(monkeypatch):
    repository = patch_repository(monkeypatch)

    node = create_document_node(db=Mock())

    result = node(
        make_state(permissions=["chat:use"])
    )

    assert result["agent_output"]["status"] == "permission_denied"
    assert result["agent_output"]["documents"] == []

    repository.assert_not_called()


def test_document_node_handles_empty_document_list(monkeypatch):
    patch_repository(monkeypatch, return_value=[])

    node = create_document_node(db=Mock())
    result = node(make_state())

    assert result["agent_output"]["status"] == "success"
    assert result["agent_output"]["documents"] == []
    assert "No matching documents" in result["agent_output"]["message"]


def test_document_node_directs_upload_to_upload_endpoint(monkeypatch):
    repository = patch_repository(monkeypatch)

    node = create_document_node(db=Mock())

    result = node(
        make_state(
            question="Upload a document",
            permissions=["documents:upload"],
        )
    )

    assert result["agent_output"]["status"] == "upload_required"
    repository.assert_not_called()


def test_document_node_denies_upload_without_permission(monkeypatch):
    repository = patch_repository(monkeypatch)

    node = create_document_node(db=Mock())

    result = node(
        make_state(
            question="Upload a document",
            permissions=["chat:use"],
        )
    )

    assert result["agent_output"]["status"] == "permission_denied"
    repository.assert_not_called()


def test_upload_permission_does_not_require_read_permission(monkeypatch):
    repository = patch_repository(monkeypatch)

    node = create_document_node(db=Mock())

    result = node(
        make_state(
            question="Upload file",
            permissions=["documents:upload"],
        )
    )

    assert result["agent_output"]["status"] == "upload_required"
    repository.assert_not_called()


def test_document_node_rejects_missing_tenant(monkeypatch):
    repository = patch_repository(monkeypatch)

    node = create_document_node(db=Mock())

    result = node(
        {
            "question": "Show my documents",
            "tenant_id": "",
            "permissions": ["documents:read"],
        }
    )

    assert result["agent_output"]["status"] == "error"
    repository.assert_not_called()

def test_document_node_handles_repository_failure(monkeypatch):
    patch_repository(
        monkeypatch,
        side_effect=RuntimeError("Database unavailable"),
    )

    node = create_document_node(db=Mock())
    result = node(make_state())

    assert result["agent_output"]["status"] == "error"
    assert result["agent_output"]["documents"] == []
    assert (
        result["agent_output"]["message"]
        == "Unable to retrieve documents at this time."
    )

def test_document_node_searches_by_filename(monkeypatch):
    repository = patch_repository(
        monkeypatch,
        return_value=[make_document()],
    )

    node = create_document_node(db=Mock())

    result = node(
        make_state("Search documents for company_policy")
    )

    assert result["agent_output"]["status"] == "success"

    assert repository.call_args.kwargs == {
        "tenant_id": TENANT_ID,
        "limit": 50,
        "offset": 0,
        "filename_query": "company_policy",
    }


def test_document_node_filters_by_ingestion_status(monkeypatch):
    repository = patch_repository(
        monkeypatch,
        return_value=[make_document()],
    )

    node = create_document_node(db=Mock())

    result = node(
        make_state("Show documents with status completed")
    )

    assert result["agent_output"]["status"] == "success"

    assert repository.call_args.kwargs["ingestion_status"] == "completed"
    assert repository.call_args.kwargs["tenant_id"] == TENANT_ID


def test_document_node_supports_pagination(monkeypatch):
    repository = patch_repository(
        monkeypatch,
        return_value=[],
    )

    node = create_document_node(db=Mock())

    result = node(
        make_state("Show my documents limit 10 offset 20")
    )

    assert result["agent_output"]["status"] == "success"

    assert repository.call_args.kwargs["limit"] == 10
    assert repository.call_args.kwargs["offset"] == 20


def test_document_node_rejects_invalid_pagination(monkeypatch):
    repository = patch_repository(monkeypatch)

    node = create_document_node(db=Mock())

    result = node(
        make_state("Show my documents limit 500")
    )

    assert result["agent_output"]["status"] == "invalid_request"
    repository.assert_not_called()


def test_document_node_retrieves_document_by_id(monkeypatch):
    document = make_document()

    repository = Mock(return_value=document)

    monkeypatch.setattr(
        "backend.agents.document_node.get_document_by_id",
        repository,
    )

    node = create_document_node(db=Mock())

    result = node(
        make_state("Show document ID 1 details")
    )

    output = result["agent_output"]

    assert output["status"] == "success"
    assert len(output["documents"]) == 1
    assert output["documents"][0]["document_id"] == 1
    assert output["documents"][0]["filename"] == "company_policy.pdf"
    assert "stored_name" not in output["documents"][0]

    repository.assert_called_once_with(
        repository.call_args.args[0],
        document_id=1,
        tenant_id=TENANT_ID,
    )


def test_document_node_returns_not_found_for_unknown_document(
    monkeypatch,
):
    repository = Mock(return_value=None)

    monkeypatch.setattr(
        "backend.agents.document_node.get_document_by_id",
        repository,
    )

    node = create_document_node(db=Mock())

    result = node(
        make_state("Show document ID 999")
    )

    assert result["agent_output"]["status"] == "not_found"
    assert result["agent_output"]["documents"] == []

    repository.assert_called_once()


def test_document_node_rejects_invalid_permissions_type():
    node = create_document_node(db=Mock())

    state = {
        "question": "Show my documents",
        "tenant_id": TENANT_ID,
        "permissions": "documents:read",
    }

    result = node(state)

    assert result["agent_output"]["status"] == "error"


def test_document_node_rejects_empty_question():
    node = create_document_node(db=Mock())

    result = node(
        make_state(question="   ")
    )

    assert result["agent_output"]["status"] == "error"
