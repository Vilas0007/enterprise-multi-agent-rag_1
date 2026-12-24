
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models.document import Document, DocumentChunk


def add_document(
    db: Session,
    document: Document | None = None,
    *,
    filename: str | None = None,
    stored_name: str | None = None,
    tenant_id: str | None = None,
    uploaded_by_user_id: int | None = None,
    size_bytes: int | None = None,
    content_type: str | None = None,
) -> Document:
    """Add a document to the database."""

    if document is None:
        required_values = {
            "filename": filename,
            "stored_name": stored_name,
            "tenant_id": tenant_id,
            "uploaded_by_user_id": uploaded_by_user_id,
            "size_bytes": size_bytes,
        }

        missing_values = [
            name
            for name, value in required_values.items()
            if value is None
        ]

        if missing_values:
            raise ValueError(
                f"Missing required document fields: {', '.join(missing_values)}"
            )

        document = Document(
            filename=filename,
            stored_name=stored_name,
            tenant_id=tenant_id,
            uploaded_by_user_id=uploaded_by_user_id,
            size_bytes=size_bytes,
            content_type=content_type,
        )

    db.add(document)
    db.flush()

    return document


def add_document_chunks(
    db: Session,
    *,
    document_id: int,
    tenant_id: str,
    chunks: list[str],
) -> list[DocumentChunk]:
    """Save document text chunks in the database."""

    document_chunks = []

    for index, chunk_text in enumerate(chunks):
        if not chunk_text or not chunk_text.strip():
            continue

        document_chunk = DocumentChunk(
            document_id=document_id,
            tenant_id=tenant_id,
            chunk_index=index,
            content=chunk_text,
        )

        document_chunks.append(document_chunk)

    if document_chunks:
        db.add_all(document_chunks)
        db.flush()

    return document_chunks


def get_document_by_id(
    db: Session,
    document_id: int,
    tenant_id: str,
) -> Document | None:
    """Get one document belonging to the specified tenant."""

    statement = select(Document).where(
        Document.id == document_id,
        Document.tenant_id == tenant_id,
    )

    return db.scalar(statement)


def get_document_chunks(
    db: Session,
    document_id: int,
    tenant_id: str,
) -> list[DocumentChunk]:
    """Get chunks belonging to one tenant-owned document."""

    statement = (
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.tenant_id == tenant_id,
        )
        .order_by(DocumentChunk.chunk_index.asc())
    )

    return list(db.scalars(statement).all())


def get_tenant_document_chunks(
    db: Session,
    tenant_id: str,
) -> list[DocumentChunk]:
    """Get all chunks belonging to a tenant."""

    statement = (
        select(DocumentChunk)
        .where(DocumentChunk.tenant_id == tenant_id)
        .order_by(
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
        )
    )

    return list(db.scalars(statement).all())


def list_tenant_documents(
    db: Session,
    *,
    tenant_id: str,
    limit: int = 50,
    offset: int = 0,
    filename_query: str | None = None,
    ingestion_status: str | None = None,
) -> list[Document]:
    """
    Return tenant documents with optional filename and status filters.

    Every query is restricted by tenant_id.
    """

    if not tenant_id or not tenant_id.strip():
        raise ValueError("Tenant ID is required.")

    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")

    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("Offset must be a non-negative integer.")

    statement = select(Document).where(
        Document.tenant_id == tenant_id
    )

    if filename_query is not None:
        filename_query = filename_query.strip()

        if not filename_query:
            raise ValueError("Filename search cannot be empty.")

        statement = statement.where(
            Document.filename.ilike(f"%{filename_query}%")
        )

    if ingestion_status is not None:
        ingestion_status = ingestion_status.strip().lower()

        if not ingestion_status:
            raise ValueError("Ingestion status cannot be empty.")

        statement = statement.where(
            Document.ingestion_status == ingestion_status
        )

    statement = (
        statement
        .order_by(
            Document.created_at.desc(),
            Document.id.desc(),
        )
        .offset(offset)
        .limit(limit)
    )

    return list(db.scalars(statement).all())
