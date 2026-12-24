import logging
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.models.user import User
from backend.repositories.document_repository import (
    add_document,
    add_document_chunks,
    get_document_by_id,
)
from backend.services.document_parser import extract_text
from backend.services.indexing_service import IndexingService
from backend.services.text_cleaner import clean_text
from backend.services.text_chunker import split_text


logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}


async def save_document(
    upload: UploadFile,
    user: User,
    db: Session,
) -> dict:
    """
    Save, process, and index an uploaded document.

    Workflow:
    1. Validate the uploaded file.
    2. Save the original file.
    3. Extract, clean, and split text.
    4. Save document metadata and chunks in SQL.
    5. Generate embeddings and index chunks in Qdrant.
    6. Return the final indexing status.
    """

    # Step 1: Validate filename and extension.
    original_name = Path(upload.filename or "upload").name
    suffix = Path(original_name).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, DOCX, CSV and TXT files are allowed.",
        )

    # Step 2: Read and validate the uploaded file.
    content = await upload.read()

    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="The uploaded file exceeds the size limit.",
        )

    # Step 3: Generate a unique stored filename.
    stored_name = f"{user.tenant_id}_{uuid4().hex}{suffix}"
    destination = settings.upload_path / stored_name

    # Step 4: Save the original uploaded file.
    destination.write_bytes(content)

    # Step 5: Extract, clean, and split document text.
    try:
        extracted_text = extract_text(destination)

        cleaned_text = clean_text(extracted_text)

        if not cleaned_text:
            raise ValueError("No readable text was found in the document.")

        chunks = split_text(
            cleaned_text,
            chunk_size=1000,
            chunk_overlap=150,
        )

        if not chunks:
            raise ValueError("Document processing did not produce any chunks.")

    except Exception as exc:
        # Remove the physical file if text processing fails.
        destination.unlink(missing_ok=True)

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Document processing failed: {str(exc)}",
        ) from exc

    # Step 6: Save document metadata and chunks in SQL.
    try:
        document = add_document(
            db,
            filename=original_name,
            stored_name=stored_name,
            tenant_id=user.tenant_id,
            uploaded_by_user_id=user.id,
            size_bytes=len(content),
            content_type=upload.content_type,
        )

        add_document_chunks(
            db,
            document_id=document.id,
            tenant_id=user.tenant_id,
            chunks=chunks,
        )

        # SQL storage and text processing are complete.
        document.ingestion_status = "completed"

        # Commit SQL before external vector indexing.
        db.commit()
        db.refresh(document)

    except Exception:
        db.rollback()

        # Remove file only when SQL storage fails.
        destination.unlink(missing_ok=True)

        raise

    # Step 7: Generate embeddings and store vectors in Qdrant.
    try:
        indexing_service = IndexingService()

        indexing_service.index_document(
            db,
            document_id=document.id,
            tenant_id=user.tenant_id,
        )

        db.refresh(document)

    except Exception:
        # Keep the original file and SQL records.
        logger.exception(
            "Document indexing failed. document_id=%s tenant_id=%s",
            document.id,
            user.tenant_id,
        )

        # Roll back any failed SQL transaction.
        db.rollback()

        # Retrieve the document again after rollback.
        document = get_document_by_id(
            db,
            document_id=document.id,
            tenant_id=user.tenant_id,
        )

        if document is None:
            raise RuntimeError("Document disappeared after indexing failure.")

        # Record the indexing failure for future retry.
        document.ingestion_status = "indexing_failed"

        db.commit()
        db.refresh(document)

    # Step 8: Return upload and indexing information.
    return {
        "document_id": document.id,
        "filename": original_name,
        "stored_name": stored_name,
        "size_bytes": len(content),
        "tenant_id": user.tenant_id,
        "chunk_count": len(chunks),
        "status": document.ingestion_status,
    }
