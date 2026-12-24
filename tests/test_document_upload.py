import pytest

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import backend.services.document_service as document_service

from backend.core.config import settings
from backend.models.document import Document, DocumentChunk
from backend.repositories.document_repository import (
    add_document,
    add_document_chunks,
    get_document_by_id,
    get_document_chunks,
)


@pytest.fixture(autouse=True)
def mock_indexing_service(monkeypatch):
    """Prevent real OpenAI and Qdrant calls during upload tests."""

    class FakeIndexingService:
        def index_document(
            self,
            db,
            *,
            document_id: int,
            tenant_id: str,
        ):
            document = get_document_by_id(
                db,
                document_id=document_id,
                tenant_id=tenant_id,
            )

            assert document is not None

            document.ingestion_status = "indexed"
            db.commit()

    monkeypatch.setattr(
        document_service,
        "IndexingService",
        FakeIndexingService,
    )


def register_user(
    client: TestClient,
    email: str,
) -> dict:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Test User",
            "password": "TestPassword123",
        },
    )

    assert response.status_code == 201

    return response.json()


def test_authenticated_user_can_upload_txt(client):
    # Register a user and receive a JWT token.
    registration = register_user(
        client,
        "upload_test@example.com",
    )

    token = registration["access_token"]

    headers = {
        "Authorization": f"Bearer {token}",
    }

    # Upload a sample TXT document.
    file_content = (
        b"Enterprise RAG document ingestion testing. "
        b"This document contains information about AI."
    )

    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "company_policy.txt",
                file_content,
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["document_id"] > 0
    assert result["filename"] == "company_policy.txt"
    assert result["chunk_count"] >= 1
    assert result["status"] == "indexed"

    # Verify the original file was saved.
    saved_file = settings.upload_path / result["stored_name"]

    assert saved_file.exists()

    # Verify original file contents.
    assert saved_file.read_bytes() == file_content


def test_upload_rejects_unsupported_file_type(client):
    registration = register_user(
        client,
        "unsupported_test@example.com",
    )

    headers = {
        "Authorization": f"Bearer {registration['access_token']}",
    }

    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "malware.exe",
                b"test content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


def test_upload_rejects_empty_file(client):
    registration = register_user(
        client,
        "empty_test@example.com",
    )

    headers = {
        "Authorization": f"Bearer {registration['access_token']}",
    }

    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_document_and_chunks_are_saved_in_database(
    client,
    db_session: Session,
):
    registration = register_user(
        client,
        "database_test@example.com",
    )

    headers = {
        "Authorization": f"Bearer {registration['access_token']}",
    }

    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "database_test.txt",
                b"This is a database verification document.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    # Verify document metadata.
    document = (
        db_session.query(Document).filter(Document.id == result["document_id"]).first()
    )

    assert document is not None
    assert document.filename == "database_test.txt"
    assert document.ingestion_status == "indexed"

    # Verify document chunks.
    chunks = (
        db_session.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document.id)
        .all()
    )

    assert len(chunks) == result["chunk_count"]
    assert len(chunks) >= 1

    assert "database verification" in chunks[0].content


def test_tenant_cannot_access_another_tenants_document(
    client,
    db_session: Session,
):
    # Register two different users.
    first_user = register_user(
        client,
        "tenant_a@example.com",
    )

    second_user = register_user(
        client,
        "tenant_b@example.com",
    )

    tenant_a = first_user["user"]["tenant_id"]
    tenant_b = second_user["user"]["tenant_id"]

    user_a_id = first_user["user"]["id"]

    # Create a document belonging to tenant A.
    document = add_document(
        db_session,
        filename="tenant_a.txt",
        stored_name="tenant_a_test_file.txt",
        tenant_id=tenant_a,
        uploaded_by_user_id=user_a_id,
        size_bytes=100,
        content_type="text/plain",
    )

    add_document_chunks(
        db_session,
        document_id=document.id,
        tenant_id=tenant_a,
        chunks=["Confidential tenant A document."],
    )

    db_session.commit()

    document_id = document.id

    # Tenant A can access its own document.
    own_document = get_document_by_id(
        db_session,
        document_id=document_id,
        tenant_id=tenant_a,
    )

    assert own_document is not None

    # Tenant B cannot access tenant A's document.
    other_document = get_document_by_id(
        db_session,
        document_id=document_id,
        tenant_id=tenant_b,
    )

    assert other_document is None

    # Tenant B cannot retrieve tenant A's chunks.
    other_chunks = get_document_chunks(
        db_session,
        document_id=document_id,
        tenant_id=tenant_b,
    )

    assert other_chunks == []


def test_upload_preserves_document_when_indexing_fails(
    client,
    db_session: Session,
    monkeypatch,
):
    class FailingIndexingService:
        def index_document(
            self,
            db,
            *,
            document_id: int,
            tenant_id: str,
        ):
            raise RuntimeError("Qdrant connection failed")

    monkeypatch.setattr(
        document_service,
        "IndexingService",
        FailingIndexingService,
    )

    registration = register_user(
        client,
        "indexing_failure@example.com",
    )

    headers = {
        "Authorization": f"Bearer {registration['access_token']}",
    }

    file_content = b"This document must be preserved if indexing fails."

    response = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "failure_test.txt",
                file_content,
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["status"] == "indexing_failed"

    # Original uploaded file must still exist.
    saved_file = settings.upload_path / result["stored_name"]

    assert saved_file.exists()
    assert saved_file.read_bytes() == file_content

    # SQL document must still exist.
    document = (
        db_session.query(Document).filter(Document.id == result["document_id"]).first()
    )

    assert document is not None
    assert document.ingestion_status == "indexing_failed"

    # SQL chunks must also remain available.
    chunks = (
        db_session.query(DocumentChunk)
        .filter(DocumentChunk.document_id == result["document_id"])
        .all()
    )

    assert len(chunks) >= 1
