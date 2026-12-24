from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.models.user import User
from backend.schemas.documents import DocumentUploadResponse
from backend.security.audit import write_audit_log
from backend.security.dependencies import require_permission
from backend.services.document_service import save_document


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=201,
)
async def upload_document(
    file: UploadFile = File(...),
    user: User = Depends(require_permission("documents:upload")),
    db: Session = Depends(get_db),
) -> dict:
    # Process the uploaded document.
    result = await save_document(file, user, db)

    # Record the upload in the audit log.
    write_audit_log(
        db,
        "document.uploaded",
        user.id,
        user.tenant_id,
        (
            f"document_id={result['document_id']}, "
            f"stored_name={result['stored_name']}, "
            f"chunks={result['chunk_count']}"
        ),
    )

    db.commit()

    return result
